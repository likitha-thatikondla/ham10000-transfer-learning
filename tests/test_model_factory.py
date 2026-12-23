
import pytest
import torch
from torch import nn

from htl.models.factory import (
    ARCHITECTURES,
    STRATEGIES,
    build_model,
    apply_batchnorm_policy,
    set_training_mode,
)


# --------------------------------------------------
# 1. Model output shape
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_model_output_shape(architecture, strategy):
    model = build_model(architecture, strategy)
    model.eval()

    x = torch.randn(2, 3, 224, 224)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (2, 7)


# --------------------------------------------------
# 2. Feature Extraction (FE)
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_feature_extraction_freezes_backbone(architecture):
    model = build_model(architecture, "FE")

    for name, parameter in model.named_parameters():
        if name.startswith(("fc.", "classifier.")):
            assert parameter.requires_grad
        else:
            assert not parameter.requires_grad


# --------------------------------------------------
# 3. Partial Fine-Tuning (PFT)
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_pft_unfreezes_exact_backbone_layers(architecture):
    model = build_model(architecture, "PFT")

    if architecture == "resnet50":
        expected_prefixes = ("layer4.",)

    elif architecture == "densenet121":
        expected_prefixes = (
            "features.denseblock4.",
            "features.norm5.",
        )

    elif architecture == "efficientnet_b0":
        expected_prefixes = (
            "features.6.",
            "features.7.",
            "features.8.",
        )

    for name, parameter in model.named_parameters():
        is_head = name.startswith(("fc.", "classifier."))
        is_expected_backbone = name.startswith(expected_prefixes)

        if is_head or is_expected_backbone:
            assert parameter.requires_grad, (
                f"{name} should be trainable"
            )
        else:
            assert not parameter.requires_grad, (
                f"{name} should be frozen"
            )


# --------------------------------------------------
# 4. Full Fine-Tuning (FFT)
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_full_fine_tuning_unfreezes_all_parameters(architecture):
    model = build_model(architecture, "FFT")

    assert all(
        parameter.requires_grad
        for parameter in model.parameters()
    )


# --------------------------------------------------
# 5. BatchNorm policy
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_batchnorm_policy(architecture, strategy):
    model = build_model(architecture, strategy)

    # Simulate the training engine calling model.train().
    model.train()

    # Reapply the project's BatchNorm policy.
    apply_batchnorm_policy(model)

    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):

            has_trainable_parameters = any(
                p.requires_grad
                for p in module.parameters(recurse=False)
            )

            if has_trainable_parameters:
                assert module.training
            else:
                assert not module.training


# --------------------------------------------------
# 6. Strategy-specific training modes
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategy_training_modes(architecture, strategy):
    model = build_model(architecture, strategy)

    # Simulate the model returning from a validation phase.
    model.eval()

    # Restore the correct mode for the selected strategy.
    set_training_mode(model, architecture, strategy)

    head = (
        model.fc
        if architecture == "resnet50"
        else model.classifier
    )

    # Classification head must always be in training mode.
    assert head.training

    if strategy == "FE":

        # Every top-level backbone module must be in eval mode.
        for name, module in model.named_children():
            if name not in ("fc", "classifier"):
                assert not module.training, (
                    f"Backbone module {name} should be in eval mode"
                )

    elif strategy == "PFT":

        # Selected PFT stages must be in training mode.
        if architecture == "resnet50":
            assert model.layer4.training
            assert not model.layer3.training

        elif architecture == "densenet121":
            assert model.features.denseblock4.training
            assert model.features.norm5.training
            assert not model.features.denseblock3.training

        elif architecture == "efficientnet_b0":
            assert model.features[6].training
            assert model.features[7].training
            assert model.features[8].training
            assert not model.features[5].training

    elif strategy == "FFT":

        # Every module must be in training mode.
        for module in model.modules():
            assert module.training


# --------------------------------------------------
# 7. Invalid architecture
# --------------------------------------------------

def test_invalid_architecture():
    with pytest.raises(ValueError):
        build_model("invalid_model", "FE")


# --------------------------------------------------
# 8. Invalid strategy
# --------------------------------------------------

def test_invalid_strategy():
    with pytest.raises(ValueError):
        build_model("resnet50", "invalid_strategy")
