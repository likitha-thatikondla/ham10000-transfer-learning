
"""Model factory for HAM10000 transfer learning."""

import re

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

from torchvision import models

from htl.utils.constants import NUM_CLASSES


# Supported architectures and transfer-learning strategies.
ARCHITECTURES = (
    "resnet50",
    "densenet121",
    "efficientnet_b0",
)

STRATEGIES = (
    "FE",
    "PFT",
    "FFT",
)


def _restore_imagenet(model, path, architecture):
    if path is not None:
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if architecture == "densenet121":
            # Historical torchvision DenseNet V1 tensors used dotted
            # denselayer names before PyTorch disallowed dots in modules.
            pattern = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.([12]\.(?:weight|bias|running_mean|running_var))$")
            renamed = {pattern.sub(r"\1\2", key): tensor for key, tensor in weights.items()}
            if len(renamed) != len(weights):
                raise ValueError("DenseNet weight names collide after legacy normalization.")
            weights = renamed
        model.load_state_dict(weights, strict=True)


def _build_backbone(architecture, pretrained, weights_path):
    """Construct a CNN and its task head, optionally loading ImageNet V1."""

    if architecture == "resnet50":
        model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained and weights_path is None else None
        )
        _restore_imagenet(model, weights_path, architecture)

        feature_dim = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feature_dim, NUM_CLASSES),
        )

    elif architecture == "densenet121":
        model = models.densenet121(
            weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained and weights_path is None else None
        )
        _restore_imagenet(model, weights_path, architecture)

        feature_dim = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feature_dim, NUM_CLASSES),
        )

    elif architecture == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained and weights_path is None else None
        )
        _restore_imagenet(model, weights_path, architecture)

        feature_dim = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feature_dim, NUM_CLASSES),
        )

    else:
        raise ValueError(
            f"Unsupported architecture: {architecture}. "
            f"Choose from {ARCHITECTURES}."
        )

    return model


def _get_head(model, architecture):
    """Return the replacement classification head."""

    if architecture == "resnet50":
        return model.fc

    return model.classifier


def _get_pft_modules(model, architecture):
    """Return the architecture-specific PFT modules."""

    if architecture == "resnet50":
        return [model.layer4]

    if architecture == "densenet121":
        return [
            model.features.denseblock4,
            model.features.norm5,
        ]

    if architecture == "efficientnet_b0":
        return [
            model.features[6],
            model.features[7],
            model.features[8],
        ]

    raise ValueError(
        f"Unsupported architecture: {architecture}"
    )


def _configure_trainable_layers(model, architecture, strategy):
    """Apply the FE, PFT or FFT trainability configuration."""

    # Freeze every parameter first.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # The replacement classification head is always trainable.
    for parameter in _get_head(model, architecture).parameters():
        parameter.requires_grad = True

    if strategy == "FE":
        # Only the classification head is trainable.
        pass

    elif strategy == "PFT":
        # Unfreeze the specified final backbone stages.
        for module in _get_pft_modules(model, architecture):
            for parameter in module.parameters():
                parameter.requires_grad = True

    elif strategy == "FFT":
        # Unfreeze the complete network.
        for parameter in model.parameters():
            parameter.requires_grad = True

    else:
        raise ValueError(
            f"Unsupported strategy: {strategy}. "
            f"Choose from {STRATEGIES}."
        )


def apply_batchnorm_policy(model):
    """
    Keep frozen BatchNorm layers in evaluation mode.

    Trainable BatchNorm layers remain in training mode.

    This policy must be reapplied after changing model modes.
    """

    for module in model.modules():
        if isinstance(module, _BatchNorm):

            has_trainable_parameters = any(
                parameter.requires_grad
                for parameter in module.parameters(recurse=False)
            )

            if has_trainable_parameters:
                module.train()
            else:
                module.eval()


def set_training_mode(model, architecture, strategy):
    """
    Set module training/evaluation modes according to strategy.

    FE:
        Backbone in eval mode; classification head in train mode.

    PFT:
        Frozen backbone stages in eval mode;
        selected backbone stages and head in train mode.

    FFT:
        Entire model in train mode.

    BatchNorm policy is reapplied afterwards.
    """

    if strategy == "FE":
        # Keep the entire model in evaluation mode.
        model.eval()

        # Only the classification head enters training mode.
        _get_head(model, architecture).train()

    elif strategy == "PFT":
        # Initially keep the entire model in evaluation mode.
        model.eval()

        # Enable training mode for selected backbone stages.
        for module in _get_pft_modules(model, architecture):
            module.train()

        # Enable training mode for the classification head.
        _get_head(model, architecture).train()

    elif strategy == "FFT":
        # Entire model enters training mode.
        model.train()

    else:
        raise ValueError(
            f"Unsupported strategy: {strategy}. "
            f"Choose from {STRATEGIES}."
        )

    # Restore the required BatchNorm behaviour.
    apply_batchnorm_policy(model)


def build_model(architecture, strategy, *, pretrained=True, weights_path=None):
    """
    Build a pretrained HAM10000 classification model.

    Args:
        architecture:
            resnet50, densenet121 or efficientnet_b0.

        strategy:
            FE, PFT or FFT.

    Returns:
        Configured PyTorch model.
    """

    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture: {architecture}. "
            f"Choose from {ARCHITECTURES}."
        )

    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unsupported strategy: {strategy}. "
            f"Choose from {STRATEGIES}."
        )

    if not pretrained and weights_path is not None:
        raise ValueError("An offline ImageNet weight path requires pretrained initialization.")
    model = _build_backbone(architecture, pretrained, weights_path)

    _configure_trainable_layers(
        model,
        architecture,
        strategy,
    )

    # Apply the correct initial training/evaluation modes.
    set_training_mode(
        model,
        architecture,
        strategy,
    )

    return model
