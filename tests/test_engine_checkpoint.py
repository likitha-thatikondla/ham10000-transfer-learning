
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, get_worker_info

from htl.data.loader import create_dataloader
from htl.data.transforms import get_train_transform
from htl.train import engine
from htl.train.checkpoint import load_checkpoint
from htl.train.completion import finalize_run, run_status
from htl.train.identity import ARTIFACT_IDENTITIES


def assert_trajectory_equal(uninterrupted, resumed):
    for a, b in zip(uninterrupted["history"], resumed["history"], strict=True):
        assert {k: v for k, v in a.items() if k.startswith("val_")} == {
            k: v for k, v in b.items() if k.startswith("val_")
        }
        assert a["learning_rates"] == b["learning_rates"]
    for field in ("model_state", "best_model_state"):
        torch.testing.assert_close(resumed[field], uninterrupted[field], rtol=0, atol=1e-6)
    assert resumed["best_epoch"] == uninterrupted["best_epoch"]
    assert resumed["best_macro_f1"] == uninterrupted["best_macro_f1"]
    assert resumed["best_val_ce"] == uninterrupted["best_val_ce"]
    assert resumed["optimizer_state"]["param_groups"] == uninterrupted["optimizer_state"]["param_groups"]
    torch.testing.assert_close(
        resumed["optimizer_state"]["state"], uninterrupted["optimizer_state"]["state"], rtol=0, atol=0,
    )
    assert resumed["scaler_state"] == uninterrupted["scaler_state"] == {}
    for field in ("epoch_completed", "global_step", "total_steps", "warmup_steps", "loader_epochs"):
        assert resumed[field] == uninterrupted[field]
    expected_rng = uninterrupted["rng_state"]
    actual_rng = resumed["rng_state"]
    assert actual_rng["python"] == expected_rng["python"]
    assert actual_rng["numpy"][0] == expected_rng["numpy"][0]
    np.testing.assert_array_equal(actual_rng["numpy"][1], expected_rng["numpy"][1])
    assert actual_rng["numpy"][2:] == expected_rng["numpy"][2:]
    for key in ("torch_cpu", "loader_generator", "validation_generator"):
        torch.testing.assert_close(actual_rng[key], expected_rng[key], rtol=0, atol=0)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(3, 7)

    def forward(self, images):
        return self.classifier(images.mean(dim=(2, 3)))


def seed_everything(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_setup(monkeypatch):
    def make_optimizer(model, architecture, strategy):
        return torch.optim.SGD(
            [
                {
                    "params": model.parameters(),
                    "lr": 1e-3,
                    "base_lr": 1e-3,
                    "group_name": "head",
                }
            ],
            momentum=0.9,
        )

    monkeypatch.setattr(engine, "build_optimizer", make_optimizer)
    monkeypatch.setattr(
        engine,
        "set_training_mode",
        lambda model, architecture, strategy: model.train(),
    )

    generator = torch.Generator().manual_seed(123)

    images = torch.randint(
        0,
        256,
        (14, 3, 8, 8),
        dtype=torch.uint8,
        generator=generator,
    )

    labels = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6] * 2,
        dtype=torch.long,
    )

    val_images = torch.randint(
        0,
        256,
        (7, 3, 8, 8),
        dtype=torch.uint8,
        generator=generator,
    )

    val_labels = torch.arange(7, dtype=torch.long)

    train_generator = torch.Generator().manual_seed(42)

    train_loader = DataLoader(
        TensorDataset(images, labels),
        batch_size=2,
        shuffle=True,
        generator=train_generator,
    )

    val_loader = DataLoader(
        TensorDataset(val_images, val_labels),
        batch_size=2,
        shuffle=False,
        generator=torch.Generator().manual_seed(43),
    )

    model = TinyModel()

    return (
        model,
        train_loader,
        val_loader,
        torch.ones(7),
    )


FIXTURE_MANIFEST = ("image_id,lesion_id,label,split\n" + "".join(
    f"image-{i},lesion-{i},{i},validation\n" for i in range(7)
)).encode()


def run_training(
    model,
    train_loader,
    val_loader,
    weights,
    run_dir,
    epochs=3,
    run_config=None,
):
    config = {"kind": "synthetic", "seed": 42, "fixture_id": "tiny", **(run_config or {})}
    if config["kind"] == "synthetic":
        config.setdefault("split_sha256", hashlib.sha256(FIXTURE_MANIFEST).hexdigest())
    return engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=epochs,
        amp=False,
        run_dir=run_dir,
        run_config=config,
    )


def write_completion_artifacts(run_dir, result):
    committed = load_checkpoint(run_dir / "last.pt")
    (run_dir / "config.yaml").write_text(json.dumps(committed["effective_config"]), encoding="utf-8")
    (run_dir / "fixture_manifest.csv").write_bytes(FIXTURE_MANIFEST)
    (run_dir / "env.json").write_text(
        json.dumps({"config_hash": result["config_hash"]}), encoding="utf-8"
    )
    keys = {
        "epoch": "epoch", "train_loss_w": "train_loss_weighted",
        "train_loss_unw": "train_loss_unweighted", "val_loss_w": "val_loss_weighted",
        "val_loss_unw": "val_loss_unweighted", "val_macro_f1": "val_macro_f1",
        "val_bal_acc": "val_balanced_accuracy", "lr_head": "lr_head",
        "lr_backbone": "lr_backbone", "epoch_time_s": "epoch_seconds",
        "peak_mem_mb": "peak_mem_mb", "is_best": "is_best",
    }
    with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows({column: row[key] for column, key in keys.items()} for row in result["history"])
    generator = torch.Generator().manual_seed(123)
    torch.randint(0, 256, (14, 3, 8, 8), dtype=torch.uint8, generator=generator)
    val_images = torch.randint(0, 256, (7, 3, 8, 8), dtype=torch.uint8, generator=generator)
    with torch.inference_mode():
        logits = result["model"](engine._prepare_images(val_images, torch.device("cpu"))).numpy()
    np.savez(
        run_dir / "val_logits.npz", image_id=np.array([f"image-{i}" for i in range(7)]),
        lesion_id=np.array([f"lesion-{i}" for i in range(7)]), y_true=np.arange(7),
        logits=logits, best_epoch=result["best_epoch"],
    )


def test_training_creates_best_and_done_and_removes_last(
    tmp_path,
    monkeypatch,
):
    model, train_loader, val_loader, weights = make_setup(monkeypatch)

    result = run_training(
        model,
        train_loader,
        val_loader,
        weights,
        tmp_path / "run",
    )

    run_dir = tmp_path / "run"

    assert result["epochs_completed"] == 3
    assert not (run_dir / "DONE").exists()
    assert (run_dir / "last.pt").is_file()
    assert run_status(run_dir, result["config_hash"]) == "training_complete"
    write_completion_artifacts(run_dir, result)
    finalize_run(run_dir, result["config_hash"], manifest_path=run_dir / "fixture_manifest.csv")
    assert run_status(run_dir, result["config_hash"]) == "done"
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "DONE").is_file()
    assert not (run_dir / "last.pt").exists()


def test_completed_run_is_not_executed_again(
    tmp_path,
    monkeypatch,
):
    model, train_loader, val_loader, weights = make_setup(monkeypatch)
    run_dir = tmp_path / "run"

    result = run_training(
        model,
        train_loader,
        val_loader,
        weights,
        run_dir,
    )

    write_completion_artifacts(run_dir, result)
    finalize_run(run_dir, result["config_hash"], manifest_path=run_dir / "fixture_manifest.csv")

    with pytest.raises(RuntimeError, match="already complete"):
        run_training(
            model,
            train_loader,
            val_loader,
            weights,
            run_dir,
        )


def test_resume_rejects_changed_configuration(
    tmp_path,
    monkeypatch,
):
    model, train_loader, val_loader, weights = make_setup(monkeypatch)
    run_dir = tmp_path / "run"

    original_save = engine.save_checkpoint_atomic

    def interrupt_after_last_checkpoint(checkpoint, path):
        original_save(checkpoint, path)

        if path.name == "last.pt":
            raise RuntimeError("Simulated interruption")

    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        interrupt_after_last_checkpoint,
    )

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        run_training(
            model,
            train_loader,
            val_loader,
            weights,
            run_dir,
        )

    assert (run_dir / "last.pt").is_file()

    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        original_save,
    )

    resumed_model, resumed_train, resumed_val, resumed_weights = (
        make_setup(monkeypatch)
    )

    with pytest.raises(ValueError, match="hash mismatch"):
        run_training(
            resumed_model,
            resumed_train,
            resumed_val,
            resumed_weights,
            run_dir,
            run_config={"seed": 99, "batch_size": 2},
        )


def test_resume_continues_from_saved_epoch(
    tmp_path,
    monkeypatch,
):
    model, train_loader, val_loader, weights = make_setup(monkeypatch)
    run_dir = tmp_path / "run"

    original_save = engine.save_checkpoint_atomic

    def interrupt_after_last_checkpoint(checkpoint, path):
        original_save(checkpoint, path)

        if path.name == "last.pt":
            raise RuntimeError("Simulated interruption")

    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        interrupt_after_last_checkpoint,
    )

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        run_training(
            model,
            train_loader,
            val_loader,
            weights,
            run_dir,
        )

    assert (run_dir / "last.pt").is_file()

    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        original_save,
    )

    resumed_model, resumed_train, resumed_val, resumed_weights = (
        make_setup(monkeypatch)
    )

    result = run_training(
        resumed_model,
        resumed_train,
        resumed_val,
        resumed_weights,
        run_dir,
    )

    assert result["epochs_completed"] == 3
    assert len(result["history"]) == 3
    assert not (run_dir / "DONE").exists()
    assert (run_dir / "last.pt").is_file()
    write_completion_artifacts(run_dir, result)
    finalize_run(run_dir, result["config_hash"], manifest_path=run_dir / "fixture_manifest.csv")
    assert (run_dir / "DONE").is_file()
    assert not (run_dir / "last.pt").exists()


def test_run_dir_and_config_must_be_provided_together(
    monkeypatch,
    tmp_path,
):
    model, train_loader, val_loader, weights = make_setup(monkeypatch)

    with pytest.raises(ValueError, match="both be provided"):
        engine.train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            architecture="resnet50",
            strategy="FE",
            class_weights=weights,
            device="cpu",
            epochs=1,
            run_dir=tmp_path / "run",
        )


def test_resumed_training_matches_uninterrupted_training(
    tmp_path,
    monkeypatch,
):
    # First execution: uninterrupted three-epoch baseline.
    seed_everything(2026)

    baseline_model, baseline_train, baseline_val, baseline_weights = (
        make_setup(monkeypatch)
    )

    baseline_result = run_training(
        baseline_model,
        baseline_train,
        baseline_val,
        baseline_weights,
        tmp_path / "baseline",
        epochs=3,
    )

    baseline_state = {
        key: value.detach().cpu().clone()
        for key, value in baseline_result["model"].state_dict().items()
    }

    # Second execution: same initialization and data, but interrupted
    # immediately after the first completed epoch checkpoint is saved.
    seed_everything(2026)

    interrupted_model, interrupted_train, interrupted_val, interrupted_weights = (
        make_setup(monkeypatch)
    )

    run_dir = tmp_path / "resumed"

    original_save = engine.save_checkpoint_atomic

    def interrupt_after_first_last_checkpoint(checkpoint, path):
        original_save(checkpoint, path)

        if path.name == "last.pt":
            raise RuntimeError("Simulated interruption after epoch checkpoint")

    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        interrupt_after_first_last_checkpoint,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated interruption after epoch checkpoint",
    ):
        run_training(
            interrupted_model,
            interrupted_train,
            interrupted_val,
            interrupted_weights,
            run_dir,
            epochs=3,
        )

    assert (run_dir / "last.pt").is_file()

    # Resume with a fresh model and freshly constructed DataLoaders.
    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        original_save,
    )

    resumed_model, resumed_train, resumed_val, resumed_weights = (
        make_setup(monkeypatch)
    )

    resumed_result = run_training(
        resumed_model,
        resumed_train,
        resumed_val,
        resumed_weights,
        run_dir,
        epochs=3,
    )

    resumed_state = {
        key: value.detach().cpu().clone()
        for key, value in resumed_result["model"].state_dict().items()
    }

    assert resumed_result["epochs_completed"] == 3
    assert len(resumed_result["history"]) == 3

    uninterrupted = load_checkpoint(tmp_path / "baseline" / "last.pt")
    resumed = load_checkpoint(run_dir / "last.pt")
    assert_trajectory_equal(uninterrupted, resumed)
    for key in baseline_state:
        torch.testing.assert_close(
            resumed_state[key],
            baseline_state[key],
            rtol=0,
            atol=1e-6,
            msg=f"Resumed model parameter mismatch: {key}",
        )


def test_resumed_scheduler_sequence_matches_uninterrupted_sequence(
    tmp_path,
    monkeypatch,
):
    original_set_lrs = engine._set_iteration_lrs

    baseline_lr_sequence = []

    def record_baseline_lrs(optimizer, step, total_steps, warmup_steps):
        original_set_lrs(
            optimizer,
            step,
            total_steps,
            warmup_steps,
        )
        baseline_lr_sequence.append(
            (
                step,
                tuple(
                    group["lr"]
                    for group in optimizer.param_groups
                ),
            )
        )

    monkeypatch.setattr(
        engine,
        "_set_iteration_lrs",
        record_baseline_lrs,
    )

    seed_everything(2026)

    model, train_loader, val_loader, weights = make_setup(monkeypatch)

    run_training(
        model,
        train_loader,
        val_loader,
        weights,
        tmp_path / "baseline",
        epochs=3,
    )

    # Capture the learning-rate sequence from the interrupted execution
    # and its resumed continuation.
    resumed_lr_sequence = []

    def record_resumed_lrs(optimizer, step, total_steps, warmup_steps):
        original_set_lrs(
            optimizer,
            step,
            total_steps,
            warmup_steps,
        )
        resumed_lr_sequence.append(
            (
                step,
                tuple(
                    group["lr"]
                    for group in optimizer.param_groups
                ),
            )
        )

    monkeypatch.setattr(
        engine,
        "_set_iteration_lrs",
        record_resumed_lrs,
    )

    seed_everything(2026)

    model, train_loader, val_loader, weights = make_setup(monkeypatch)

    run_dir = tmp_path / "resumed"

    original_save = engine.save_checkpoint_atomic

    def interrupt_after_first_last_checkpoint(checkpoint, path):
        original_save(checkpoint, path)

        if path.name == "last.pt":
            raise RuntimeError("Simulated interruption")

    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        interrupt_after_first_last_checkpoint,
    )

    with pytest.raises(RuntimeError, match="Simulated interruption"):
        run_training(
            model,
            train_loader,
            val_loader,
            weights,
            run_dir,
            epochs=3,
        )

    monkeypatch.setattr(
        engine,
        "save_checkpoint_atomic",
        original_save,
    )

    resumed_model, resumed_train, resumed_val, resumed_weights = (
        make_setup(monkeypatch)
    )

    run_training(
        resumed_model,
        resumed_train,
        resumed_val,
        resumed_weights,
        run_dir,
        epochs=3,
    )

    assert len(baseline_lr_sequence) == len(resumed_lr_sequence)
    assert baseline_lr_sequence == resumed_lr_sequence


class WorkerImages(Dataset):
    """Synthetic asymmetric images with the actual project train transforms."""

    def __init__(self, split, events=None):
        self.split = split
        self.events = events
        self.transform = get_train_transform() if split == "train" else None
        self.pixels = np.random.default_rng(123).integers(0, 256, (32, 32, 3), dtype=np.uint8)

    def __len__(self):
        return 14

    def __getitem__(self, index):
        worker = get_worker_info()
        if self.events is not None:
            import os

            with (self.events / f"worker-{worker.id}.txt").open("a", encoding="utf-8") as stream:
                stream.write(f"{os.getpid()}\n")
        if self.transform is None:
            return torch.from_numpy(self.pixels.copy()).permute(2, 0, 1), index % 7
        # Encode draws from all three worker RNGs in addition to PIL augmentation.
        image = self.transform(Image.fromarray(self.pixels))
        image[0, 0, :3] = torch.tensor([
            random.randrange(256), np.random.randint(256), torch.randint(256, ()).item(),
        ], dtype=torch.uint8)
        return image, index % 7


class WorkerModel(TinyModel):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.3)

    def forward(self, images):
        features = images[:, :, :8, :8].mean(dim=(2, 3))
        return self.classifier(self.dropout(features))


def worker_setup(seed, events=None):
    seed_everything(seed)
    return (
        WorkerModel(),
        create_dataloader(WorkerImages("train", events), "train", batch_size=2, pin_memory=False),
        create_dataloader(WorkerImages("validation"), "validation", batch_size=7, pin_memory=False),
        torch.ones(7),
    )


def test_two_persistent_workers_resume_stochastic_training(tmp_path, monkeypatch):
    def optimizer(model, *_):
        return torch.optim.AdamW(
            [{"params": model.parameters(), "group_name": "head"}],
            lr=1e-3,
        )

    monkeypatch.setattr(engine, "build_optimizer", optimizer)
    monkeypatch.setattr(engine, "set_training_mode", lambda model, *_: model.train())
    baseline = tmp_path / "baseline"
    interrupted = tmp_path / "interrupted"
    events = tmp_path / "worker-events"
    events.mkdir()
    # Use fresh process workers for each call. Within each call, each worker
    # must keep its PID across epochs.
    run_training(*worker_setup(81, events), baseline)
    for worker_id in range(2):
        pids = (events / f"worker-{worker_id}.txt").read_text(encoding="utf-8").splitlines()
        assert len(set(pids)) == 1
        assert len(pids) > 14

    original_save = engine.save_checkpoint_atomic

    def interrupt(checkpoint, path):
        original_save(checkpoint, path)
        if path.name == "last.pt" and checkpoint["epoch_completed"] == 1:
            raise RuntimeError("interrupted with persistent workers")

    with monkeypatch.context() as hook:
        hook.setattr(engine, "save_checkpoint_atomic", interrupt)
        with pytest.raises(RuntimeError, match="interrupted with persistent workers"):
            run_training(*worker_setup(81), interrupted)
    # The new process state deliberately differs until checkpoint restoration.
    run_training(*worker_setup(19), interrupted)
    assert_trajectory_equal(
        load_checkpoint(baseline / "last.pt"), load_checkpoint(interrupted / "last.pt"),
    )


@pytest.mark.parametrize("mutation", ["class_weights", "split_sha256", "cache_sha256",
                                      "index_sha256", "pretrained_weight_sha256",
                                      "source_tree_sha256", "pin_memory", "validation_seed",
                                      "drop_last", "optimizer"])
def test_effective_input_changes_reject_resume_before_mutation(tmp_path, monkeypatch, mutation):
    identity = {name: "a" * 64 for name in ARTIFACT_IDENTITIES}
    run_training(*make_setup(monkeypatch), tmp_path, run_config=identity)
    files = {path: path.read_bytes() for path in tmp_path.iterdir()}
    model, train, val, weights = make_setup(monkeypatch)
    initial = {key: value.clone() for key, value in model.state_dict().items()}
    if mutation == "class_weights":
        weights[1] += 1
    elif mutation in identity:
        identity[mutation] = "b" * 64
    elif mutation == "pin_memory":
        train.pin_memory = True
    elif mutation == "validation_seed":
        val.generator.manual_seed(12)
    elif mutation == "drop_last":
        val = DataLoader(val.dataset, batch_size=2, drop_last=True, generator=val.generator)
    else:
        original = engine.build_optimizer

        def optimizer(*args):
            opt = original(*args)
            opt.param_groups[0]["lr"] *= 2
            return opt

        monkeypatch.setattr(engine, "build_optimizer", optimizer)

    with pytest.raises(ValueError, match="hash mismatch"):
        run_training(model, train, val, weights, tmp_path, run_config=identity)
    torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == files


@pytest.mark.parametrize("missing", ARTIFACT_IDENTITIES)
def test_production_requires_verified_identity_before_creating_run(tmp_path, monkeypatch, missing):
    identity = dict.fromkeys(ARTIFACT_IDENTITIES, "a" * 64)
    del identity[missing]
    identity["kind"] = "production"
    run_dir = tmp_path / "run"
    with pytest.raises(ValueError, match=missing):
        run_training(*make_setup(monkeypatch), run_dir, run_config=identity)
    assert not run_dir.exists()


@pytest.mark.parametrize("failure_path", ["last.pt", "best.pt"])
def test_selection_transaction_recovers_after_failed_write(tmp_path, monkeypatch, failure_path):
    # Epoch 1 wins on F1; epoch 2 wins only on its lower CE; epoch 3 loses
    # despite lower CE. Recovery must preserve the exact epoch 2 selection.
    metrics = [(0.5, 0.8), (0.5, 0.7), (0.4, 0.5)]
    epoch_calls = []

    def validate(*_):
        f1, ce = metrics[len(epoch_calls)]
        epoch_calls.append(f1)
        return {"val_macro_f1": f1, "val_loss_unweighted": ce, "val_loss_weighted": ce,
                "val_balanced_accuracy": f1}

    monkeypatch.setattr(engine, "_run_validation", validate)
    original_save = engine.save_checkpoint_atomic

    def interrupt(checkpoint, path):
        if path.name == failure_path and checkpoint.get("epoch_completed", checkpoint.get("epoch")) == 2:
            (path.parent / f".{path.name}.deadbeef.tmp").write_bytes(b"abandoned write")
            raise RuntimeError("failed epoch two write")
        original_save(checkpoint, path)

    with monkeypatch.context() as hook:
        hook.setattr(engine, "save_checkpoint_atomic", interrupt)
        with pytest.raises(RuntimeError, match="failed epoch two write"):
            run_training(*make_setup(monkeypatch), tmp_path)
    committed = load_checkpoint(tmp_path / "last.pt")
    last_epoch = 1 if failure_path == "last.pt" else 2
    assert committed["epoch_completed"] == last_epoch
    assert load_checkpoint(tmp_path / "best.pt")["epoch"] == 1
    assert not (tmp_path / "DONE").exists()
    assert len(list(tmp_path.glob("*.tmp"))) == 1
    del epoch_calls[last_epoch:]
    result = run_training(*make_setup(monkeypatch), tmp_path)
    selected = load_checkpoint(tmp_path / "best.pt")
    committed = load_checkpoint(tmp_path / "last.pt")
    assert not list(tmp_path.glob("*.tmp"))
    assert [row["is_best"] for row in result["history"]] == [True, True, False]
    assert selected["epoch"] == committed["best_epoch"] == 2
    assert selected["best_val_macro_f1"] == committed["best_macro_f1"] == 0.5
    assert selected["best_val_loss_unweighted"] == committed["best_val_ce"] == 0.7
    torch.testing.assert_close(selected["model_state"], committed["best_model_state"], rtol=0, atol=0)


def test_finalization_requires_artifacts_and_recovers_after_done(tmp_path, monkeypatch):
    result = run_training(*make_setup(monkeypatch), tmp_path)
    config_hash = result["config_hash"]
    with pytest.raises(ValueError, match="requires a nonempty"):
        finalize_run(tmp_path, config_hash, manifest_path=tmp_path / "fixture_manifest.csv")
    assert not (tmp_path / "DONE").exists()
    assert (tmp_path / "last.pt").is_file()
    write_completion_artifacts(tmp_path, result)
    original_unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path.name == "last.pt":
            raise OSError("interrupted after DONE")
        return original_unlink(path, *args, **kwargs)

    with monkeypatch.context() as hook:
        hook.setattr(Path, "unlink", interrupt)
        with pytest.raises(OSError, match="interrupted after DONE"):
            finalize_run(tmp_path, config_hash, manifest_path=tmp_path / "fixture_manifest.csv")
    assert (tmp_path / "DONE").is_file()
    assert (tmp_path / "last.pt").is_file()
    with pytest.raises(ValueError, match="hash mismatch"):
        run_status(tmp_path, "not-the-effective-hash")
    artifact = tmp_path / "metrics.csv"
    original_metrics = artifact.read_bytes()
    artifact.write_bytes(b"unexpected replacement")
    with pytest.raises(ValueError, match="artifact hashes"):
        run_status(tmp_path, config_hash)
    assert (tmp_path / "last.pt").is_file()
    artifact.write_bytes(original_metrics)
    stale = tmp_path / "last.pt"
    original_checkpoint = stale.read_bytes()
    stale.write_bytes(b"an unrelated checkpoint")
    with pytest.raises(ValueError, match="does not match the retained"):
        run_status(tmp_path, config_hash)
    assert stale.read_bytes() == b"an unrelated checkpoint"
    stale.write_bytes(original_checkpoint)
    finalize_run(tmp_path, config_hash, manifest_path=tmp_path / "fixture_manifest.csv")
    assert not (tmp_path / "last.pt").exists()
    assert run_status(tmp_path, config_hash) == "done"
    for name in ("best.pt", "val_logits.npz", "config.yaml", "metrics.csv", "env.json"):
        assert (tmp_path / name).is_file()
