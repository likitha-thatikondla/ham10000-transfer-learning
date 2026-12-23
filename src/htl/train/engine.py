
"""Training engine for HAM10000 transfer-learning experiments."""

import pickle
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from htl.data.loader import EpochDataLoader, require_training_split
from htl.eval.metrics import validation_classification_scores

from htl.models.factory import set_training_mode
from htl.train.optimizer import build_optimizer
from htl.train.checkpoint import (
    CHECKPOINT_VERSION,
    best_matches_checkpoint,
    capture_rng_state,
    clean_checkpoint_temps,
    compute_config_hash,
    load_checkpoint,
    restore_rng_state,
    restore_training_state,
    save_checkpoint_atomic,
    selected_checkpoint,
    validate_config_hash,
    validate_epoch_progress,
    validate_precision_state,
    validate_rng_state,
)
from htl.train.completion import run_status
from htl.train.identity import build_checkpoint_config, loader_generator, require_production_digests
from htl.utils.constants import NUM_CLASSES

EPOCH_BUDGETS = {"FE": 15, "PFT": 25, "FFT": 30}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MAX_GRAD_NORM = 1.0

def _prepare_images(images, device):
    """Transfer uint8 images and normalize them on the target device."""

    if images.dtype != torch.uint8:
        raise TypeError(
            f"Expected uint8 image batches, got {images.dtype}."
        )

    images = images.to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    ).div(255.0)

    mean = torch.tensor(
        IMAGENET_MEAN,
        device=device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        device=device,
        dtype=torch.float32,
    ).view(1, 3, 1, 1)

    return (images - mean) / std

def _set_iteration_lrs(optimizer, step, total_steps, warmup_steps):
    """Apply linear warm-up followed by cosine decay."""

    if total_steps < 1:
        raise ValueError("The training schedule needs at least one step.")

    if not 0 <= step < total_steps:
        raise ValueError("step must be within the training schedule.")

    if not 1 <= warmup_steps <= total_steps:
        raise ValueError("warmup_steps must be within the training schedule.")

    if step < warmup_steps:
        if warmup_steps == 1:
            factor = 0.01
        else:
            factor = 0.01 + 0.99 * step / (warmup_steps - 1)
    else:
        decay_steps = total_steps - warmup_steps

        if decay_steps == 1:
            factor = 0.0
        else:
            progress = (step - warmup_steps) / (decay_steps - 1)
            factor = 0.5 * (1.0 + np.cos(np.pi * progress))

    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * factor

def _weighted_loss_denominator(targets, class_weights):
    """Return target-class weight sum for weighted-mean cross entropy."""

    return class_weights[targets].sum().item()

def _run_validation(model, loader, device, class_weights, amp_enabled):
    """Evaluate on validation data only."""

    model.eval()

    weighted_loss_sum = 0.0
    weighted_loss_denominator = 0.0
    unweighted_loss_sum = 0.0
    sample_count = 0

    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for images, targets in loader:
            images = _prepare_images(images, device)
            targets = targets.to(
                device=device,
                dtype=torch.long,
                non_blocking=True,
            )

            if device.type == "cuda":
                images = images.contiguous(
                    memory_format=torch.channels_last
                )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(images)

            logits_fp32 = logits.float()

            weighted_loss = F.cross_entropy(
                logits_fp32,
                targets,
                weight=class_weights,
                reduction="sum",
            )

            unweighted_loss = F.cross_entropy(
                logits_fp32,
                targets,
                reduction="sum",
            )

            weighted_loss_sum += weighted_loss.item()
            weighted_loss_denominator += (
                _weighted_loss_denominator(targets, class_weights)
            )
            unweighted_loss_sum += unweighted_loss.item()
            sample_count += targets.size(0)

            predictions = logits_fp32.argmax(dim=1)
            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    if sample_count == 0:
        raise ValueError("Validation DataLoader produced no samples.")

    if weighted_loss_denominator <= 0:
        raise ValueError("Weighted validation loss denominator is zero.")

    macro_f1, balanced_accuracy = validation_classification_scores(
        all_targets, all_predictions
    )
    return {
        "val_loss_weighted": weighted_loss_sum / weighted_loss_denominator,
        "val_loss_unweighted": unweighted_loss_sum / sample_count,
        "val_macro_f1": macro_f1,
        "val_balanced_accuracy": balanced_accuracy,
    }

def _logical_learning_rates(optimizer):
    """Return one learning rate per logical parameter group."""

    rates = {}

    for index, group in enumerate(optimizer.param_groups):
        name = group.get("group_name", f"group_{index}")
        lr = float(group["lr"])

        if name in rates and not np.isclose(rates[name], lr):
            raise RuntimeError(
                f"Parameter groups named '{name}' have different LRs."
            )

        rates[name] = lr

    return rates

def reconcile_best_checkpoint(checkpoint, path):
    """Repair best.pt if a prior writer stopped after committing last.pt."""
    selected = selected_checkpoint(checkpoint)
    try:
        persisted = load_checkpoint(path)
    except (FileNotFoundError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError):
        persisted = {}
    if not best_matches_checkpoint(persisted, selected):
        save_checkpoint_atomic(selected, path)


def train_model(
    model,
    train_loader,
    val_loader,
    architecture,
    strategy,
    class_weights,
    device=None,
    epochs=None,
    amp=True,
    run_dir=None,
    run_config=None,
    *,
    verified_inputs=None,
    authorization=None,
):
    """
    Train one architecture/strategy configuration.

    When run_dir and run_config are provided, training is checkpointed
    after every completed epoch and automatically resumed from last.pt.

    The completed last.pt remains until finalize_run validates the run artifacts.
    There is no test DataLoader in this training path.
    """

    if strategy not in EPOCH_BUDGETS:
        raise ValueError(
            f"Invalid strategy '{strategy}'. "
            f"Choose from {tuple(EPOCH_BUDGETS)}."
        )

    if epochs is None:
        epochs = EPOCH_BUDGETS[strategy]

    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError("epochs must be a positive integer.")

    require_training_split(train_loader, "train")
    require_training_split(val_loader, "validation")
    if len(train_loader) < 1:
        raise ValueError("Training DataLoader has no batches.")

    if len(val_loader) < 1:
        raise ValueError("Validation DataLoader has no batches.")

    if (run_dir is None) != (run_config is None):
        raise ValueError(
            "run_dir and run_config must either both be provided or both "
            "be omitted."
        )

    checkpointing = run_dir is not None

    if checkpointing and not isinstance(run_config, dict):
        raise TypeError("run_config must be a dictionary.")

    device = torch.device("cpu" if device is None else device)
    production = checkpointing and run_config.get("kind", "production") == "production"
    if production:
        from htl.train.authorization import RunAuthorization

        require_production_digests(run_config)
        if type(authorization) is not RunAuthorization:
            raise PermissionError("Production training requires explicit run authorization and M1 disposition.")
        if device.type != "cuda" or not amp or not isinstance(run_config.get("resolved"), dict):
            raise ValueError("Production requires resolved settings, CUDA and FP16 AMP.")
        authorization.require(Path(run_dir).name, run_config["resolved"], device, verified_inputs)
    elif checkpointing and run_config.get("kind") == "cuda_readiness":
        from htl.train.cuda_readiness import require_probe

        require_probe(train_loader, val_loader, device, amp, strategy, epochs)
    elif device.type == "cuda":
        raise PermissionError("The synthetic training profile is CPU-only.")

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    amp_enabled = bool(amp and device.type == "cuda")
    measure_steps = checkpointing and run_config.get("kind") == "cuda_readiness" and strategy == "FFT"

    class_weights = torch.as_tensor(
        class_weights,
        dtype=torch.float32,
        device="cpu",
    )

    if class_weights.shape != (NUM_CLASSES,):
        raise ValueError("class_weights must contain exactly seven values.")

    if not torch.isfinite(class_weights).all():
        raise ValueError("class_weights contains non-finite values.")

    if (class_weights <= 0).any():
        raise ValueError("All class weights must be positive.")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch
    run_path = Path(run_dir) if checkpointing else None
    checkpoint = None
    config_hash = None
    optimizer_options = {}

    if checkpointing:
        # Construct parameter groups without moving or loading the model.
        # Optimizer creation itself does not update parameters.
        resolved = run_config.get("resolved")
        if resolved is not None:
            optimizer_options["settings"] = resolved["optimizer"]
        preflight_optimizer = build_optimizer(model, architecture, strategy, **optimizer_options)
        effective_config = build_checkpoint_config(
            run_config, model, preflight_optimizer, train_loader, val_loader,
            architecture=architecture, strategy=strategy, epochs=epochs,
            device=device, amp_enabled=amp_enabled, class_weights=class_weights,
            normalization=(IMAGENET_MEAN, IMAGENET_STD), max_grad_norm=MAX_GRAD_NORM,
            verified_inputs=verified_inputs,
        )
        config_hash = compute_config_hash(effective_config)
        last_path = run_path / "last.pt"
        best_path = run_path / "best.pt"
        if (run_path / "DONE").exists():
            run_status(run_path, config_hash)
            raise RuntimeError(f"Run is already complete (DONE marker exists): {run_path}")
        if last_path.exists():
            # CPU deserialization keeps CPU and loader RNG tensors on CPU.
            checkpoint = load_checkpoint(last_path)
            validate_config_hash(checkpoint, effective_config)
            validate_precision_state(checkpoint, amp_enabled=amp_enabled)
            validate_rng_state(checkpoint["rng_state"], loader_generator(train_loader),
                               loader_generator(val_loader), expect_cuda=device.type == "cuda")
            validate_epoch_progress(checkpoint, epochs=epochs, steps_per_epoch=steps_per_epoch)
        elif best_path.exists():
            raise ValueError("Found best.pt without an authoritative last.pt or valid DONE.")
        clean_checkpoint_temps(run_path)
        del preflight_optimizer

    class_weights = class_weights.to(device)
    model = model.to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    optimizer = build_optimizer(model, architecture, strategy, **optimizer_options)
    for group in optimizer.param_groups:
        group["base_lr"] = group["lr"]
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history = []
    best_macro_f1 = float("-inf")
    best_val_ce = float("inf")
    best_epoch = None
    best_model_state = None
    global_step = 0
    total_scaler_skips = 0
    start_epoch = 0

    if checkpoint is not None:
        restore_training_state(checkpoint, model, optimizer, scaler, cuda=device.type == "cuda")
        start_epoch = checkpoint["epoch_completed"]
        global_step = checkpoint["global_step"]
        history = checkpoint["history"]
        best_macro_f1 = checkpoint["best_macro_f1"]
        best_val_ce = checkpoint["best_val_ce"]
        best_epoch = checkpoint["best_epoch"]
        best_model_state = checkpoint["best_model_state"]
        total_scaler_skips = checkpoint["total_scaler_skips"]
        restore_rng_state(
            checkpoint["rng_state"],
            loader_generator(train_loader),
            loader_generator(val_loader),
        )
        for loader, epoch in zip((train_loader, val_loader), checkpoint["loader_epochs"], strict=True):
            if type(loader) is EpochDataLoader:
                loader.epochs_started = epoch
        reconcile_best_checkpoint(checkpoint, best_path)
        del checkpoint

    for epoch in range(start_epoch, epochs):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        epoch_start = perf_counter()

        set_training_mode(model, architecture, strategy)

        train_weighted_loss_sum = 0.0
        train_weighted_loss_denominator = 0.0
        train_unweighted_loss_sum = 0.0
        train_sample_count = 0
        epoch_scaler_skips = 0
        max_preclip_grad_norm = 0.0

        step_seconds = []
        for images, targets in train_loader:
            if measure_steps:
                torch.cuda.synchronize(device)
                step_start = perf_counter()
            images = _prepare_images(images, device)
            targets = targets.to(
                device=device,
                dtype=torch.long,
                non_blocking=True,
            )

            if device.type == "cuda":
                images = images.contiguous(
                    memory_format=torch.channels_last
                )

            _set_iteration_lrs(
                optimizer,
                global_step,
                total_steps,
                warmup_steps,
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                logits = model(images)

            logits_fp32 = logits.float()

            weighted_loss = F.cross_entropy(
                logits_fp32,
                targets,
                weight=class_weights,
            )

            unweighted_loss = F.cross_entropy(
                logits_fp32,
                targets,
            )

            scaler.scale(weighted_loss).backward()
            scaler.unscale_(optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=MAX_GRAD_NORM,
            )

            max_preclip_grad_norm = max(
                max_preclip_grad_norm,
                float(grad_norm.detach().item()),
            )

            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            if amp_enabled and scaler.get_scale() < previous_scale:
                epoch_scaler_skips += 1
                total_scaler_skips += 1

            batch_size = targets.size(0)

            weighted_loss_sum = F.cross_entropy(
                logits_fp32.detach(),
                targets,
                weight=class_weights,
                reduction="sum",
            )

            train_weighted_loss_sum += weighted_loss_sum.item()
            train_weighted_loss_denominator += (
                _weighted_loss_denominator(targets, class_weights)
            )

            train_unweighted_loss_sum += (
                unweighted_loss.detach().item() * batch_size
            )
            train_sample_count += batch_size

            if measure_steps:
                torch.cuda.synchronize(device)
                step_seconds.append(perf_counter() - step_start)
            global_step += 1

        if train_sample_count == 0:
            raise ValueError("Training DataLoader produced no samples.")

        if train_weighted_loss_denominator <= 0:
            raise ValueError("Weighted training loss denominator is zero.")

        train_metrics = {
            "train_loss_weighted": (
                train_weighted_loss_sum / train_weighted_loss_denominator
            ),
            "train_loss_unweighted": (
                train_unweighted_loss_sum / train_sample_count
            ),
        }

        val_metrics = _run_validation(
            model,
            val_loader,
            device,
            class_weights,
            amp_enabled,
        )

        current_macro_f1 = val_metrics["val_macro_f1"]
        current_val_ce = val_metrics["val_loss_unweighted"]

        is_best = (
            current_macro_f1 > best_macro_f1
            or (
                current_macro_f1 == best_macro_f1
                and current_val_ce < best_val_ce
            )
        )

        if is_best:
            best_macro_f1 = current_macro_f1
            best_val_ce = current_val_ce
            best_epoch = epoch + 1

            best_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        logical_lrs = _logical_learning_rates(optimizer)

        epoch_record = {
            "epoch": epoch + 1,
            **train_metrics,
            **val_metrics,
            "learning_rates": logical_lrs,
            "lr_head": logical_lrs.get("head"),
            "lr_backbone": logical_lrs.get("backbone_trainable"),
            "epoch_seconds": perf_counter() - epoch_start,
            "scaler_step_skips": epoch_scaler_skips,
            "max_preclip_grad_norm": max_preclip_grad_norm,
            "best_epoch_so_far": best_epoch,
            "is_best": is_best,
        }

        if device.type == "cuda":
            peak_memory_bytes = torch.cuda.max_memory_allocated(device)
            epoch_record["peak_gpu_memory_bytes"] = peak_memory_bytes
            epoch_record["peak_mem_mb"] = peak_memory_bytes / (1024 ** 2)
        else:
            epoch_record["peak_gpu_memory_bytes"] = None
            epoch_record["peak_mem_mb"] = None

        if measure_steps:
            epoch_record["readiness_step_seconds"] = step_seconds
        history.append(epoch_record)

        if checkpointing:
            checkpoint = {
                "checkpoint_version": CHECKPOINT_VERSION,
                "config_hash": config_hash,
                "epochs": epochs,
                "effective_config": effective_config,
                "model_state": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "epoch_completed": epoch + 1,
                "global_step": global_step,
                "total_steps": total_steps,
                "warmup_steps": warmup_steps,
                "best_macro_f1": best_macro_f1,
                "best_val_ce": best_val_ce,
                "best_epoch": best_epoch,
                "best_model_state": best_model_state,
                "history": history,
                "total_scaler_skips": total_scaler_skips,
                "loader_epochs": [getattr(loader, "epochs_started", None)
                                  for loader in (train_loader, val_loader)],
                "rng_state": capture_rng_state(
                    loader_generator(train_loader), loader_generator(val_loader),
                    include_cuda=device.type == "cuda",
                ),
            }

            # Commit the epoch first. The selected artifact is recoverable
            # from this checkpoint even if the second write is interrupted.
            save_checkpoint_atomic(checkpoint, last_path)
            if is_best:
                save_checkpoint_atomic(selected_checkpoint(checkpoint), best_path)

    if best_model_state is None:
        raise RuntimeError("Training completed without a best model.")

    model.load_state_dict(best_model_state)
    model.to(device)

    return {
        "model": model,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
        "best_val_loss_unweighted": best_val_ce,
        "best_model_state": best_model_state,
        "total_scaler_step_skips": total_scaler_skips,
        "epochs_completed": epochs,
        "device": str(device),
        "amp_enabled": amp_enabled,
        "config_hash": config_hash,
    }
