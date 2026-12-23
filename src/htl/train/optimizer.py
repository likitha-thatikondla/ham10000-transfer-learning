
"""Optimizer and parameter-group construction."""

import torch
from torch import nn


HEAD_LR = 1e-3
BACKBONE_LR = 1e-4
WEIGHT_DECAY = 0.01


def _get_head_parameter_ids(model, architecture):
    """Get parameter IDs belonging to the classification head."""

    if architecture == "resnet50":
        head = model.fc

    elif architecture in ("densenet121", "efficientnet_b0"):
        head = model.classifier

    else:
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    return {
        id(parameter)
        for parameter in head.parameters()
    }


def _get_normalization_parameter_ids(model):
    """Get parameter IDs belonging to normalization layers."""

    normalization_types = (
        nn.modules.batchnorm._BatchNorm,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.modules.instancenorm._InstanceNorm,
    )

    parameter_ids = set()

    for module in model.modules():
        if isinstance(module, normalization_types):
            for parameter in module.parameters(recurse=False):
                parameter_ids.add(id(parameter))

    return parameter_ids


def build_optimizer(model, architecture, strategy, *, settings=None):
    """
    Build AdamW with separate head and backbone parameter groups.

    Trainable parameters are divided into:
        - Head parameters
        - Trainable backbone parameters

    Biases and normalization parameters receive zero weight decay.

    Args:
        model: Configured model from build_model().
        architecture: resnet50, densenet121 or efficientnet_b0.
        strategy: FE, PFT or FFT.

    Returns:
        Configured torch.optim.AdamW optimizer.
    """

    if strategy not in ("FE", "PFT", "FFT"):
        raise ValueError(
            f"Unsupported strategy: {strategy}"
        )

    head_parameter_ids = _get_head_parameter_ids(
        model,
        architecture,
    )

    normalization_parameter_ids = (
        _get_normalization_parameter_ids(model)
    )

    # Four groups are required because head and backbone
    # have different learning rates, while bias/norm
    # parameters must have zero weight decay.

    head_decay = []
    head_no_decay = []

    backbone_decay = []
    backbone_no_decay = []

    seen_parameter_ids = set()

    for name, parameter in model.named_parameters():

        # Frozen parameters must not enter the optimizer.
        if not parameter.requires_grad:
            continue

        parameter_id = id(parameter)

        # Prevent duplicate parameter assignment.
        if parameter_id in seen_parameter_ids:
            raise ValueError(
                f"Duplicate parameter detected: {name}"
            )

        seen_parameter_ids.add(parameter_id)

        is_head = parameter_id in head_parameter_ids

        is_bias = name.endswith(".bias")

        is_normalization = (
            parameter_id in normalization_parameter_ids
        )

        exclude_weight_decay = (
            is_bias or is_normalization
        )

        if is_head:
            if exclude_weight_decay:
                head_no_decay.append(parameter)
            else:
                head_decay.append(parameter)

        else:
            if exclude_weight_decay:
                backbone_no_decay.append(parameter)
            else:
                backbone_decay.append(parameter)

    parameter_groups = []
    rates = settings or {"head_lr": HEAD_LR, "backbone_lr": BACKBONE_LR, "weight_decay": WEIGHT_DECAY}

    # Classification head groups.
    if head_decay:
        parameter_groups.append({
            "params": head_decay,
            "lr": rates["head_lr"],
            "weight_decay": rates["weight_decay"],
            "group_name": "head",
        })

    if head_no_decay:
        parameter_groups.append({
            "params": head_no_decay,
            "lr": rates["head_lr"],
            "weight_decay": 0.0,
            "group_name": "head",
        })

    # Trainable backbone groups.
    if strategy in ("PFT", "FFT"):

        if backbone_decay:
            parameter_groups.append({
                "params": backbone_decay,
                "lr": rates["backbone_lr"],
                "weight_decay": rates["weight_decay"],
                "group_name": "backbone_trainable",
            })

        if backbone_no_decay:
            parameter_groups.append({
                "params": backbone_no_decay,
                "lr": rates["backbone_lr"],
                "weight_decay": 0.0,
                "group_name": "backbone_trainable",
            })

    # Verify that every trainable parameter was assigned.
    expected_parameter_ids = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    if seen_parameter_ids != expected_parameter_ids:
        raise RuntimeError(
            "Optimizer parameter groups do not cover "
            "exactly the trainable model parameters."
        )

    return torch.optim.AdamW(parameter_groups)
