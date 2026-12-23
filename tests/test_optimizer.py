
import pytest
from torch import nn

from htl.models.factory import (
    ARCHITECTURES,
    STRATEGIES,
    build_model,
)
from htl.train.optimizer import (
    HEAD_LR,
    BACKBONE_LR,
    WEIGHT_DECAY,
    build_optimizer,
)


# --------------------------------------------------
# 1. Optimizer creation
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_optimizer_creation(architecture, strategy):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    assert optimizer is not None


# --------------------------------------------------
# 2. All trainable parameters are included
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_optimizer_covers_trainable_parameters(
    architecture, strategy
):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    expected_ids = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }

    optimizer_ids = [
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    assert set(optimizer_ids) == expected_ids


# --------------------------------------------------
# 3. No duplicate parameters
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_optimizer_has_no_duplicate_parameters(
    architecture, strategy
):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    parameter_ids = [
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    ]

    assert len(parameter_ids) == len(set(parameter_ids))


# --------------------------------------------------
# 4. Frozen parameters are excluded
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_optimizer_excludes_frozen_parameters(
    architecture, strategy
):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    for parameter in model.parameters():
        if not parameter.requires_grad:
            assert id(parameter) not in optimizer_ids


# --------------------------------------------------
# 5. Correct learning rates
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_optimizer_learning_rates(architecture, strategy):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    for group in optimizer.param_groups:

        if group["group_name"] == "head":
            assert group["lr"] == HEAD_LR

        elif group["group_name"] == "backbone_trainable":
            assert strategy in ("PFT", "FFT")
            assert group["lr"] == BACKBONE_LR

        else:
            pytest.fail(
                f"Unexpected optimizer group: {group['group_name']}"
            )


# --------------------------------------------------
# 6. Correct weight decay
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_optimizer_weight_decay(architecture, strategy):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    for group in optimizer.param_groups:

        assert group["weight_decay"] in (
            0.0,
            WEIGHT_DECAY,
        )

        assert group["weight_decay"] >= 0


# --------------------------------------------------
# 7. Bias and normalization parameters have zero decay
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_bias_and_norm_parameters_have_zero_decay(
    architecture, strategy
):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    no_decay_ids = set()

    for module in model.modules():

        if isinstance(
            module,
            (
                nn.modules.batchnorm._BatchNorm,
                nn.LayerNorm,
                nn.GroupNorm,
                nn.modules.instancenorm._InstanceNorm,
            ),
        ):
            for parameter in module.parameters(recurse=False):
                no_decay_ids.add(id(parameter))

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if name.endswith(".bias") or id(parameter) in no_decay_ids:

            matching_groups = [
                group
                for group in optimizer.param_groups
                if any(
                    id(p) == id(parameter)
                    for p in group["params"]
                )
            ]

            assert len(matching_groups) == 1
            assert matching_groups[0]["weight_decay"] == 0.0


# --------------------------------------------------
# 8. FE has no trainable backbone group
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_fe_has_only_head_groups(architecture):
    model = build_model(architecture, "FE")

    optimizer = build_optimizer(
        model,
        architecture,
        "FE",
    )

    group_names = {
        group["group_name"]
        for group in optimizer.param_groups
    }

    assert group_names == {"head"}


# --------------------------------------------------
# 9. PFT and FFT have backbone groups
# --------------------------------------------------

@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", ("PFT", "FFT"))
def test_finetuning_has_backbone_groups(
    architecture, strategy
):
    model = build_model(architecture, strategy)

    optimizer = build_optimizer(
        model,
        architecture,
        strategy,
    )

    group_names = {
        group["group_name"]
        for group in optimizer.param_groups
    }

    assert group_names == {
        "head",
        "backbone_trainable",
    }


# --------------------------------------------------
# 10. Invalid strategy
# --------------------------------------------------

def test_invalid_optimizer_strategy():
    model = build_model("resnet50", "FE")

    with pytest.raises(ValueError):
        build_optimizer(
            model,
            "resnet50",
            "INVALID",
        )
