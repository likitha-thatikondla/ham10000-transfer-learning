"""Bounded CUDA evidence on generated inputs using the existing training engine."""

import math
from pathlib import Path

import torch
from torch.utils.data import Dataset

from htl.data.loader import EpochDataLoader, _EpochDataset, create_dataloader
from htl.eval.artifacts import write_json
from htl.models.factory import build_model
from htl.train import engine
from htl.train.authorization import production_device
from htl.train.checkpoint import load_checkpoint, validate_precision_state
from htl.train.runner import _determinism
from htl.utils.seeding import seed_everything

BATCH = 64
WARMUP = 3
TIMED = 20


class _ProbeDataset(Dataset):
    def __init__(self, split, batches):
        self.split = split
        self.samples = batches * BATCH
        generator = torch.Generator().manual_seed(42 if split == "train" else 43)
        self.images = torch.randint(256, (BATCH, 3, 224, 224), dtype=torch.uint8, generator=generator)

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        return self.images[index % BATCH], index % 7


def require_probe(train, validation, device, amp, strategy, epochs):
    """Reject data-backed loaders and plans beyond the supported probes."""
    expected = {"FFT": (1, WARMUP + TIMED), "FE": (2, 2)}.get(strategy)
    if device.type != "cuda" or not amp or expected != (epochs, len(train)) or len(validation) != 1:
        raise PermissionError("CUDA readiness requires FP16 and the bounded synthetic probe plan.")
    for loader in (train, validation):
        if (type(loader) is not EpochDataLoader or type(loader.dataset) is not _EpochDataset
                or type(loader.dataset.dataset) is not _ProbeDataset or loader.batch_size != BATCH
                or loader.num_workers != 0):
            raise PermissionError("CUDA readiness permits only generated probe data.")


class _ProbeInterrupted(Exception):
    pass


def _execute(architecture, strategy, weight, output, *, interrupt=False):
    seed_everything(42)
    epochs, batches = (1, WARMUP + TIMED) if strategy == "FFT" else (2, 2)
    train, validation = [
        create_dataloader(_ProbeDataset(split, count), split, batch_size=BATCH, num_workers=0)
        for split, count in (("train", batches), ("validation", 1))
    ]
    model = build_model(architecture, strategy, pretrained=True, weights_path=weight)
    if strategy == "FE":
        trainable = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        initial_head = {name: tensor.clone() for name, tensor in model.named_parameters() if name in trainable}
        initial_backbone = {name: tensor.clone() for name, tensor in model.state_dict().items()
                            if name not in trainable}
    else:
        initial_bn = {name: tensor.clone() for name, tensor in model.named_buffers()
                      if name.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    device = production_device("cuda:0")
    save = engine.save_checkpoint_atomic

    def interrupt_after_last(checkpoint, path):
        save(checkpoint, path)
        if Path(path).name == "last.pt" and checkpoint["epoch_completed"] == 1:
            raise _ProbeInterrupted()

    output.mkdir(parents=True, exist_ok=True)
    if interrupt:
        engine.save_checkpoint_atomic = interrupt_after_last
    try:
        with _determinism(device):
            result = engine.train_model(
                model, train, validation, architecture, strategy, [1.0] * 7,
                device=device, epochs=epochs, run_dir=output,
                run_config={"kind": "cuda_readiness", "fixture_id": "generated-r2-v1", "seed": 42},
            )
    except _ProbeInterrupted:
        if not interrupt:
            raise
    else:
        if interrupt:
            raise RuntimeError("Expected an interruption after the first durable epoch.")
        assert result["amp_enabled"]
    finally:
        engine.save_checkpoint_atomic = save
    checkpoint = load_checkpoint(output / "last.pt")
    validate_precision_state(checkpoint, amp_enabled=True)
    if checkpoint["epoch_completed"] != (1 if interrupt else epochs):
        raise ValueError("Unexpected durable probe epoch.")
    assert checkpoint["optimizer_state"]["state"]
    assert checkpoint["total_scaler_skips"] < checkpoint["global_step"]
    weights = checkpoint["model_state"]
    if strategy == "FE":
        assert all(torch.equal(tensor, weights[name]) for name, tensor in initial_backbone.items())
        assert any(not torch.equal(tensor, weights[name]) for name, tensor in initial_head.items())
    else:
        assert initial_bn and any(not torch.equal(tensor, weights[name])
                                  for name, tensor in initial_bn.items())
    return checkpoint


def benchmark(architecture, weight, output):
    import resource  # Linux Colab process high-water RSS.

    checkpoint = _execute(architecture, "FFT", weight, output)
    record = checkpoint["history"][0]
    seconds = record["readiness_step_seconds"][WARMUP:]
    assert len(seconds) == TIMED and all(math.isfinite(x) and x > 0 for x in seconds)
    return {
        "images_per_second": TIMED * BATCH / sum(seconds),
        "warmup_steps": WARMUP, "timed_steps": TIMED,
        "step_seconds": seconds, "peak_gpu_memory_bytes": record["peak_gpu_memory_bytes"],
        "scaler_step_skips": checkpoint["total_scaler_skips"],
        "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }


def check_frozen_backbone(architecture, weight, output):
    checkpoint = _execute(architecture, "FE", weight, output)
    return {"frozen_backbone_and_buffers_equal": True, "global_step": checkpoint["global_step"],
            "scaler_step_skips": checkpoint["total_scaler_skips"]}


def start_resume_probe(weight, output):
    uninterrupted = _execute("efficientnet_b0", "FE", weight, output / "uninterrupted")
    interrupted = _execute("efficientnet_b0", "FE", weight, output / "interrupted", interrupt=True)
    assert uninterrupted["global_step"] == 4 and interrupted["global_step"] == 2
    assert not (output / "interrupted/best.pt").exists()
    write_json(output / "interruption.json", {"control_epoch": 2, "committed_epoch": 1,
                                             "durable_global_step": 2})


def finish_resume_probe(weight, output):
    reference = load_checkpoint(output / "uninterrupted/last.pt")
    initial = load_checkpoint(output / "interrupted/last.pt")
    validate_precision_state(initial, amp_enabled=True)
    if initial["epoch_completed"] == 1:
        resumed = _execute("efficientnet_b0", "FE", weight, output / "interrupted")
    elif initial["epoch_completed"] == 2:
        resumed = initial
    else:
        raise ValueError("Unexpected Drive checkpoint epoch.")
    assert reference["config_hash"] == resumed["config_hash"]
    assert reference["global_step"] == resumed["global_step"] == 4
    assert reference["scaler_state"] == resumed["scaler_state"]
    assert torch.equal(reference["rng_state"]["torch_cpu"], resumed["rng_state"]["torch_cpu"])
    first, second = reference["history"][-1], resumed["history"][-1]
    f1_delta = abs(first["val_macro_f1"] - second["val_macro_f1"])
    ce_delta = abs(first["val_loss_unweighted"] - second["val_loss_unweighted"])
    assert f1_delta <= 0.02 and ce_delta <= 0.01
    assert (output / "interrupted/best.pt").is_file()
    assert all(torch.equal(a, b) for a, b in zip(reference["rng_state"]["torch_cuda"], resumed["rng_state"]["torch_cuda"], strict=True))
    return {"scope": "generated input only", "global_step": 4, "scaler_state_matches": True,
            "val_macro_f1_delta": f1_delta, "val_loss_delta": ce_delta,
            "cpu_and_cuda_rng_match": True}
