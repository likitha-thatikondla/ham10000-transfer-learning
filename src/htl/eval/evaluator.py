"""Validation inference and the gated one-pass test entry point."""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from htl.data.dataset import HAM10000Dataset
from htl.data.loader import DEFAULT_EVAL_BATCH_SIZE
from htl.data.normalization import IMAGENET_MEAN, IMAGENET_STD, normalize_batch
from htl.eval.artifacts import (
    json_metrics, manifest_members, read_resolved_config, validate_membership,
    validate_selection, verify_file, write_json, write_logits,
)
from htl.eval.bootstrap import cluster_bootstrap
from htl.eval.metrics import Predictions, compute_metrics
from htl.eval.protocol import authorize_test
from htl.models.factory import build_model
from htl.train.checkpoint import best_matches_checkpoint, load_checkpoint, selected_checkpoint
from htl.utils.constants import CLASS_NAMES, NUM_CLASSES
from htl.utils.hashing import sha256_file


class _EvaluationSamples(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        image_id, lesion_id = self.dataset.sample_identity(index)
        return image, label, image_id, lesion_id


def _load_model(config, selected, device):
    if (tuple(config["classification"]["labels"]) != CLASS_NAMES
            or config["input"]["normalization"] != [list(IMAGENET_MEAN), list(IMAGENET_STD)]):
        raise ValueError("Checkpoint uses incompatible class ordering or normalization.")
    with torch.random.fork_rng(devices=[]):
        model = build_model(config["architecture"], config["strategy"], pretrained=False)
    cls = type(model)
    if config["model"]["type"] != f"{cls.__module__}.{cls.__qualname__}":
        raise ValueError("Selected checkpoint does not match the resolved model type.")
    expected = [[name, list(value.shape), str(value.dtype)] for name, value in model.state_dict().items()]
    saved = selected["model_state"]
    saved_structure = [[name, list(value.shape), str(value.dtype)] for name, value in saved.items()]
    if expected != config["model"]["state"] or expected != saved_structure:
        raise ValueError("Selected checkpoint does not match the resolved model structure.")
    model.load_state_dict(saved, strict=True)
    model.to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    return model.eval()


def _predict(model, dataset, device, workers, amp, resolution, batch_size):
    loader = DataLoader(
        _EvaluationSamples(dataset), batch_size=batch_size, shuffle=False,
        drop_last=False, num_workers=workers, pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(42),
    )
    scores, labels, images, lesions = [], [], [], []
    with torch.inference_mode():
        for image, label, image_id, lesion_id in loader:
            image = normalize_batch(image, device, resolution=resolution)
            if device.type == "cuda":
                image = image.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(image)
            if logits.shape != (len(label), NUM_CLASSES) or not torch.isfinite(logits).all():
                raise ValueError("Expected seven finite logits per evaluation image.")
            scores.append(logits.float().cpu().numpy())
            labels.append(label.numpy())
            images.extend(image_id)
            lesions.extend(lesion_id)
    return Predictions(np.concatenate(scores), np.concatenate(labels), images, lesions)


def _evaluate(run_dir, *, manifest, cache, index, split, permit, device, workers, n_resamples,
              expected_config_hash=None, verified_inputs=None, source_check=None):
    run_dir = Path(run_dir)
    selected_path = run_dir / "best.pt"
    selected = load_checkpoint(selected_path)
    if expected_config_hash is not None and selected["config_hash"] != expected_config_hash:
        raise ValueError("Best checkpoint configuration differs from the caller's expected identity.")
    config = read_resolved_config(run_dir / "config.yaml", selected["config_hash"])
    if (type(selected["epoch"]) is not int or not 1 <= selected["epoch"] <= config["schedule"]["epochs"]):
        raise ValueError("Best checkpoint epoch is outside the configured training budget.")
    if split == "validation":
        identity = config["run_config"]
        if verified_inputs is None:
            verify_file(manifest, identity.get("split_sha256"), "split manifest")
            verify_file(index, identity.get("index_sha256"), "cache index")
            verify_file(cache, identity.get("cache_sha256"), "cache")
        else:
            from htl.train.preflight import VerifiedInputs

            if type(verified_inputs) is not VerifiedInputs:
                raise ValueError("Invalid verified input receipt.")
            verified_inputs.verify_evaluation(manifest, cache, index, identity)
        last = load_checkpoint(run_dir / "last.pt")
        if (last["epoch_completed"] != config["schedule"]["epochs"]
                or not best_matches_checkpoint(selected, selected_checkpoint(last))):
            raise ValueError("Best checkpoint differs from the completed training selection.")
    expected = manifest_members(manifest, split)
    model = _load_model(config, selected, device)
    resolved = config["run_config"].get("resolved", {})
    resolution = resolved.get("preprocess", {}).get("resolution", 224)
    batch_size = resolved.get("loader", {}).get("inference_batch_size", DEFAULT_EVAL_BATCH_SIZE)
    dataset = HAM10000Dataset(cache, index, manifest, split, test_permit=permit, resolution=resolution)
    predictions = _predict(model, dataset, device, workers,
                           amp=device.type == "cuda" and (split == "test" or config["amp_fp16"]),
                           resolution=resolution, batch_size=batch_size)
    validate_membership(predictions, expected)
    metrics = compute_metrics(predictions)
    if split == "validation":
        validate_selection(metrics.scores, selected, cuda=config["amp_fp16"])
    intervals = cluster_bootstrap(predictions, n_resamples=n_resamples)
    if verified_inputs is not None:
        verified_inputs.require_current()
    if source_check is not None:
        source_check()
    stem = "val" if split == "validation" else "test"
    path = run_dir / f"{stem}_logits.npz"
    write_logits(path, predictions, selected["epoch"])
    report = json_metrics({
        "split": split, "image_count": len(predictions.y_true), "best_epoch": selected["epoch"],
        "config_hash": selected["config_hash"], "checkpoint_sha256": sha256_file(selected_path),
        "logits_sha256": sha256_file(path), "scores": metrics.scores, "per_class": metrics.per_class,
        "confusion_matrix": metrics.confusion_matrix.tolist(),
        "normalized_confusion_matrix": metrics.normalized_confusion_matrix.tolist(),
        "bootstrap": {"seed": 42, "resamples": n_resamples, **asdict(intervals)},
    })
    write_json(run_dir / f"{stem}_metrics.json", report)
    return report


def evaluate_validation(run_dir, *, manifest, cache, index, device="cpu", workers=2,
                        n_resamples=2000, expected_config_hash=None, verified_inputs=None,
                        source_check=None):
    """Evaluate completed training's best weights before run finalization."""
    if (Path(run_dir) / "DONE").exists():
        raise ValueError("Validation artifacts are immutable after DONE.")
    return _evaluate(run_dir, manifest=manifest, cache=cache, index=index, split="validation",
                     permit=None, device=torch.device(device), workers=workers, n_resamples=n_resamples,
                     expected_config_hash=expected_config_hash, verified_inputs=verified_inputs,
                     source_check=source_check)


def evaluate_test(freeze, *, repo_root, runs_dir, run_ids, manifest, cache, index,
                  device="cpu", workers=2, n_resamples=2000, dry_run=False):
    """Evaluate the entire frozen run list under one logged invocation."""
    permit = authorize_test(freeze, repo_root=repo_root, runs_dir=runs_dir, run_ids=run_ids,
                            manifest=manifest, cache=cache, index=index, dry_run=dry_run)
    if permit is None:
        return {}
    return {
        run_id: _evaluate(Path(runs_dir) / run_id, manifest=manifest, cache=cache, index=index,
                          split="test", permit=permit, device=torch.device(device), workers=workers,
                          n_resamples=n_resamples)
        for run_id in run_ids
    }
