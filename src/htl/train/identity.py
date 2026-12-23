"""Effective checkpoint identity for a single training run."""

import os
import platform
import re
from importlib.metadata import version

import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.dataloader import default_collate

from htl.data.dataset import HAM10000Dataset
from htl.data.loader import EpochDataLoader
from htl.utils.constants import CLASS_NAMES
from htl.utils.hashing import sha256_file


ARTIFACT_IDENTITIES = (
    "data_manifest_sha256",
    "split_sha256",
    "cache_sha256",
    "index_sha256",
    "pretrained_weight_sha256",
    "source_tree_sha256",
)


def require_production_digests(metadata):
    for field in ARTIFACT_IDENTITIES:
        digest = metadata.get(field)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None:
            raise ValueError(f"Production run_config requires a verified {field}.")


def loader_generator(loader):
    return getattr(loader, "generator", None)


def _type_name(value):
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _loader_identity(loader, split, fixture, run_seed):
    if not isinstance(loader, DataLoader) or loader.batch_size is None:
        raise ValueError("Checkpointing requires a DataLoader with a fixed batch size.")
    if loader.collate_fn is not default_collate or not getattr(loader, "in_order", True):
        raise ValueError("Checkpointing requires ordered loading with default collation.")

    if type(loader) is EpochDataLoader:
        dataset = loader.dataset.dataset
        shuffle = loader.sampler.shuffle
        rng_protocol = "epoch-worker-seed-v1"
    else:
        dataset = loader.dataset
        shuffle = type(loader.sampler) is RandomSampler
        rng_protocol = "single-process-v1"
        if (
            not fixture
            or loader.num_workers != 0
            or type(loader.sampler) not in (RandomSampler, SequentialSampler)
            or (shuffle and (
                loader.sampler.replacement
                or loader.sampler.num_samples != len(dataset)
                or loader.sampler.generator is not loader.generator
            ))
        ):
            raise ValueError("Use create_dataloader for checkpointed worker processes.")

    dataset_split = getattr(dataset, "split", None)
    if dataset_split is not None and dataset_split != split:
        raise ValueError(f"Expected the {split} loader, received {dataset_split}.")

    generator = loader_generator(loader)
    generator_seed = generator.initial_seed() if generator is not None else None
    if not fixture:
        if type(dataset) is not HAM10000Dataset or not dataset.uses_default_transform:
            raise ValueError("Production checkpoints require the canonical dataset and transforms.")
        if (
            dataset_split != split
            or shuffle != (split == "train")
            or loader.drop_last != (split == "train")
            or generator_seed != run_seed
        ):
            raise ValueError(f"Production {split} loader settings differ from the run protocol.")

    context = loader.multiprocessing_context
    return {
        "split": split,
        "dataset_type": _type_name(dataset),
        "dataset_size": len(dataset),
        "batches": len(loader),
        "batch_size": loader.batch_size,
        "drop_last": loader.drop_last,
        "shuffle": shuffle,
        "workers": loader.num_workers,
        "persistent_workers": loader.persistent_workers,
        "pin_memory": loader.pin_memory,
        "pin_memory_device": loader.pin_memory_device,
        "prefetch_factor": loader.prefetch_factor,
        "timeout": loader.timeout,
        "worker_context": context.get_start_method() if context is not None else None,
        "generator_seed": generator_seed,
        "rng_protocol": rng_protocol,
    }


def build_checkpoint_config(
    run_config, model, optimizer, train_loader, val_loader, *,
    architecture, strategy, epochs, device, amp_enabled, class_weights,
    normalization, max_grad_norm, verified_inputs=None,
):
    """Combine observed runtime settings with verified caller-supplied provenance."""
    kind = run_config.get("kind", "production")
    if kind not in ("production", "synthetic", "cuda_readiness"):
        raise ValueError("Unsupported run_config kind.")
    seed = run_config.get("seed")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("run_config requires a nonnegative integer seed below 2**63.")
    metadata = dict(run_config, kind=kind)
    fixture = kind != "production"
    resolved = metadata.get("resolved")
    if resolved is not None:
        from htl.train.configuration import check_resolved
        from htl.train.preflight import VerifiedInputs

        check_resolved(resolved)
        if type(verified_inputs) is not VerifiedInputs:
            raise ValueError("Resolved training requires a verified input receipt.")
        if (any(metadata.get(key) != value for key, value in verified_inputs.identity().items())
                or (resolved["architecture"], resolved["strategy"], resolved["kind"], resolved["seed"], resolved["epochs"])
                != (architecture, strategy, kind, seed, epochs)):
            raise ValueError("Resolved training metadata differs from active settings or inputs.")
    if fixture:
        fixture_id = metadata.get("fixture_id")
        expected_device = "cuda" if kind == "cuda_readiness" else "cpu"
        if device.type != expected_device or not isinstance(fixture_id, str) or not fixture_id.strip():
            raise ValueError("Fixture checkpoints require their designated device and a nonempty fixture_id.")
        for loader in (train_loader, val_loader):
            dataset = loader.dataset.dataset if type(loader) is EpochDataLoader else loader.dataset
            if isinstance(dataset, HAM10000Dataset) and resolved is None:
                raise ValueError("Synthetic checkpoint metadata cannot describe HAM10000 datasets.")
    else:
        require_production_digests(metadata)
        for field in ARTIFACT_IDENTITIES:
            metadata[field] = metadata[field].lower()

    train_generator = loader_generator(train_loader)
    if train_generator is not None and train_generator is loader_generator(val_loader):
        raise ValueError("Use independent training and validation DataLoader generators.")
    train = _loader_identity(train_loader, "train", fixture, seed)
    validation = _loader_identity(val_loader, "validation", fixture, seed)
    if resolved is not None:
        _require_runtime(resolved, model, optimizer, train_loader, val_loader, train, validation,
                         verified_inputs, normalization, max_grad_norm, amp_enabled, class_weights, device)
    if not fixture and verified_inputs is None:
        training_data = train_loader.dataset.dataset
        validation_data = val_loader.dataset.dataset
        for attribute in ("cache_path", "index_path", "manifest_path"):
            if getattr(training_data, attribute).resolve() != getattr(validation_data, attribute).resolve():
                raise ValueError(f"Training and validation must share the same {attribute}.")
        for attribute, key in (("manifest_path", "split_sha256"), ("index_path", "index_sha256")):
            if sha256_file(getattr(training_data, attribute)) != metadata[key]:
                raise ValueError(f"Production {key} does not match the active loader file.")

    names = {id(param): name for name, param in model.named_parameters()}
    groups = []
    for group in optimizer.param_groups:
        settings = {key: value for key, value in group.items() if key != "params"}
        settings["parameters"] = [names[id(param)] for param in group["params"]]
        groups.append(settings)

    return {
        "run_config": metadata,
        "architecture": architecture,
        "strategy": strategy,
        "model": {
            "type": _type_name(model),
            "state": [(name, list(tensor.shape), str(tensor.dtype))
                      for name, tensor in model.state_dict().items()],
        },
        "train_loader": train,
        "validation_loader": validation,
        "classification": {
            "labels": CLASS_NAMES,
            "class_weights": class_weights.detach().cpu().tolist(),
            "loss": "weighted-cross-entropy-fp32;unweighted-validation-tiebreak",
            "label_smoothing": 0.0,
        },
        "input": {
            "recipe": "ham10000-lanczos224-pil-cpu-augmentation-v1" if not fixture else "fixture",
            "normalization": normalization,
        },
        "optimizer": {"type": _type_name(optimizer), "groups": groups},
        "schedule": {
            "recipe": "iteration-linear-epoch1-from-1pct-cosine-to-zero-v1",
            "epochs": epochs,
            "steps_per_epoch": len(train_loader),
        },
        "device": str(device),
        "amp_fp16": amp_enabled,
        "channels_last": device.type == "cuda",
        "max_grad_norm": max_grad_norm,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": {name: version(name)
                         for name in ("torch", "torchvision", "numpy", "pandas", "Pillow", "scikit-learn")},
            "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_devices": torch.cuda.device_count() if device.type == "cuda" else 0,
        },
        "determinism": determinism_identity(),
    }


def determinism_identity():
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cpu_threads": torch.get_num_threads(),
    }


def _require_runtime(config, model, optimizer, train_loader, val_loader, train, val, verified,
                     normalization, max_grad_norm, amp, class_weights, device):
    from htl.models.factory import _get_head
    from htl.train.optimizer import _get_normalization_parameter_ids

    data, loading, training = config["preprocess"], config["loader"], config["train"]
    rates = config["optimizer"]
    for split, state, loader in (("train", train, train_loader), ("eval", val, val_loader)):
        dataset = loader.dataset.dataset if type(loader) is EpochDataLoader else None
        if (type(dataset) is not HAM10000Dataset or not dataset.uses_default_transform
                or dataset.resolution != data["resolution"]
                or (split == "train" and dataset.augmentation != config["augmentation"])):
            raise ValueError("Active data transforms differ from the resolved recipe.")
        verified.verify_evaluation(dataset.manifest_path, dataset.cache_path, dataset.index_path,
                                   verified.identity())
        expected = {
            "batch_size": training["batch_size"] if split == "train" else loading["inference_batch_size"],
            "workers": loading["workers"], "pin_memory": loading["pin_memory"],
            "persistent_workers": loading["persistent_workers"], "shuffle": loading[split + "_shuffle"],
            "drop_last": loading[split + "_drop_last"], "generator_seed": config["seed"],
        }
        if any(state[key] != value for key, value in expected.items()):
            raise ValueError(f"Active {split} loader differs from resolved settings.")
    head = _get_head(model, config["architecture"])
    if (head[0].p, head[1].in_features, head[1].out_features) != (
        config["head"]["dropout"], config["feature_dim"], config["head"]["outputs"]
    ):
        raise ValueError("Active classifier differs from the resolved model head.")
    trainable = {id(param) for param in head.parameters()}
    if config["freeze"] == "pft-modules-and-head":
        for name in config["pft_modules"]:
            trainable.update(id(param) for param in model.get_submodule(name).parameters())
    elif config["freeze"] == "all":
        trainable = {id(param) for param in model.parameters()}
    if trainable != {id(param) for param in model.parameters() if param.requires_grad}:
        raise ValueError("Active freeze map differs from the resolved strategy.")
    names = {id(param): name for name, param in model.named_parameters()}
    head_ids = {id(param) for param in head.parameters()}
    norm_ids = _get_normalization_parameter_ids(model)
    seen = []
    if type(optimizer) is not torch.optim.AdamW:
        raise ValueError("Resolved training requires AdamW.")
    for group in optimizer.param_groups:
        for param in group["params"]:
            key = id(param)
            seen.append(key)
            desired_lr = rates["head_lr" if key in head_ids else "backbone_lr"]
            desired_decay = 0.0 if key in norm_ids or names[key].endswith(".bias") else rates["weight_decay"]
            if group["lr"] != desired_lr or group["weight_decay"] != desired_decay:
                raise ValueError("Active optimizer groups differ from the resolved LR/decay policy.")
    if set(seen) != trainable or len(seen) != len(trainable):
        raise ValueError("Active optimizer coverage differs from the resolved trainable parameters.")
    if (tuple(map(tuple, normalization)) != (tuple(data["mean"]), tuple(data["std"]))
            or max_grad_norm != training["gradient_clip"] or amp != (training["amp"] == "fp16")
            or (device.type == "cuda") != training["channels_last"]
            or not torch.equal(class_weights.detach().cpu(), torch.tensor(verified.weights, dtype=torch.float32))):
        raise ValueError("Active normalization, clipping, precision or class weights differ from resolved settings.")
