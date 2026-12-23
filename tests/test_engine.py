
"""Tests for the HAM10000 training engine."""

import inspect

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from htl.train import engine

class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(3, 7)

    def forward(self, images):
        return self.classifier(images.mean(dim=(2, 3)))

def make_loaders():
    torch.manual_seed(42)

    train_images = torch.randint(
        0, 256, (14, 3, 8, 8), dtype=torch.uint8
    )
    train_labels = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6] * 2,
        dtype=torch.long,
    )

    val_images = torch.randint(
        0, 256, (7, 3, 8, 8), dtype=torch.uint8
    )
    val_labels = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6],
        dtype=torch.long,
    )

    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=2,
        shuffle=False,
    )

    val_loader = DataLoader(
        TensorDataset(val_images, val_labels),
        batch_size=2,
        shuffle=False,
    )

    return train_loader, val_loader

def make_test_optimizer(model, architecture, strategy):
    return torch.optim.SGD(
        [
            {
                "params": model.parameters(),
                "lr": 1e-3,
                "base_lr": 1e-3,
                "group_name": "head",
            }
        ],
        momentum=0.0,
    )

@pytest.fixture
def synthetic_setup(monkeypatch):
    monkeypatch.setattr(
        engine,
        "build_optimizer",
        make_test_optimizer,
    )

    monkeypatch.setattr(
        engine,
        "set_training_mode",
        lambda model, architecture, strategy: model.train(),
    )

    model = TinyModel()
    train_loader, val_loader = make_loaders()
    class_weights = torch.ones(7, dtype=torch.float32)

    return model, train_loader, val_loader, class_weights

def make_schedule_optimizer():
    parameter = nn.Parameter(torch.tensor(1.0))

    return torch.optim.SGD(
        [
            {
                "params": [parameter],
                "lr": 1e-3,
                "base_lr": 1e-3,
            }
        ]
    )

# ---------------------------------------------------------
# Learning-rate scheduler tests
# ---------------------------------------------------------

def test_warmup_starts_at_one_percent():
    optimizer = make_schedule_optimizer()

    engine._set_iteration_lrs(
        optimizer, step=0, total_steps=12, warmup_steps=4
    )

    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)

def test_warmup_reaches_peak_learning_rate():
    optimizer = make_schedule_optimizer()

    engine._set_iteration_lrs(
        optimizer, step=3, total_steps=12, warmup_steps=4
    )

    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)

def test_cosine_schedule_reaches_zero_at_last_step():
    optimizer = make_schedule_optimizer()

    engine._set_iteration_lrs(
        optimizer, step=11, total_steps=12, warmup_steps=4
    )

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)

def test_invalid_scheduler_step_is_rejected():
    optimizer = make_schedule_optimizer()

    with pytest.raises(ValueError):
        engine._set_iteration_lrs(
            optimizer, step=12, total_steps=12, warmup_steps=4
        )

def test_invalid_warmup_length_is_rejected():
    optimizer = make_schedule_optimizer()

    with pytest.raises(ValueError):
        engine._set_iteration_lrs(
            optimizer, step=0, total_steps=12, warmup_steps=0
        )

# ---------------------------------------------------------
# Training tests
# ---------------------------------------------------------

def test_training_completes_requested_epochs(synthetic_setup):
    model, train_loader, val_loader, weights = synthetic_setup

    result = engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=2,
        amp=True,
    )

    assert result["epochs_completed"] == 2
    assert len(result["history"]) == 2
    assert result["best_epoch"] in (1, 2)
    assert result["device"] == "cpu"
    assert result["amp_enabled"] is False

def test_training_returns_best_model_state(synthetic_setup):
    model, train_loader, val_loader, weights = synthetic_setup

    result = engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=2,
        amp=False,
    )

    assert result["best_model_state"] is not None

    for key, value in result["best_model_state"].items():
        assert torch.equal(
            result["model"].state_dict()[key].cpu(),
            value,
        )

def test_best_epoch_uses_macro_f1_then_lower_ce(
    synthetic_setup,
    monkeypatch,
):
    model, train_loader, val_loader, weights = synthetic_setup

    validation_results = [
        {
            "val_loss_weighted": 1.0,
            "val_loss_unweighted": 0.8,
            "val_macro_f1": 0.70,
            "val_balanced_accuracy": 0.70,
        },
        {
            "val_loss_weighted": 0.9,
            "val_loss_unweighted": 0.6,
            "val_macro_f1": 0.70,
            "val_balanced_accuracy": 0.72,
        },
        {
            "val_loss_weighted": 0.8,
            "val_loss_unweighted": 0.7,
            "val_macro_f1": 0.65,
            "val_balanced_accuracy": 0.68,
        },
    ]

    calls = {"count": 0}

    def fake_validation(*args, **kwargs):
        result = validation_results[calls["count"]]
        calls["count"] += 1
        return result

    monkeypatch.setattr(engine, "_run_validation", fake_validation)

    result = engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=3,
        amp=False,
    )

    assert result["best_epoch"] == 2
    assert result["best_val_macro_f1"] == pytest.approx(0.70)
    assert result["best_val_loss_unweighted"] == pytest.approx(0.60)

def test_equal_macro_f1_and_equal_ce_keeps_earlier_epoch(
    synthetic_setup,
    monkeypatch,
):
    model, train_loader, val_loader, weights = synthetic_setup

    metrics = {
        "val_loss_weighted": 0.8,
        "val_loss_unweighted": 0.6,
        "val_macro_f1": 0.7,
        "val_balanced_accuracy": 0.7,
    }

    monkeypatch.setattr(
        engine,
        "_run_validation",
        lambda *args, **kwargs: metrics,
    )

    result = engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=2,
        amp=False,
    )

    assert result["best_epoch"] == 1

def test_epoch_history_contains_required_metrics(synthetic_setup):
    model, train_loader, val_loader, weights = synthetic_setup

    result = engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=2,
        amp=False,
    )

    required_fields = {
        "epoch",
        "train_loss_weighted",
        "train_loss_unweighted",
        "val_loss_weighted",
        "val_loss_unweighted",
        "val_macro_f1",
        "val_balanced_accuracy",
        "lr_head",
        "epoch_seconds",
        "peak_mem_mb",
        "is_best",
    }

    for record in result["history"]:
        assert required_fields.issubset(record.keys())
        assert record["epoch_seconds"] >= 0
        assert isinstance(record["is_best"], bool)

# ---------------------------------------------------------
# Weighted-loss tests
# ---------------------------------------------------------

def test_weighted_loss_denominator_uses_target_class_weights():
    weights = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    )
    targets = torch.tensor([0, 2, 2, 6])

    denominator = engine._weighted_loss_denominator(
        targets,
        weights,
    )

    assert denominator == pytest.approx(14.0)

def test_validation_weighted_loss_matches_torch_weighted_mean():
    model = TinyModel()
    images = torch.randint(
        0, 256, (4, 3, 8, 8), dtype=torch.uint8
    )
    targets = torch.tensor([0, 2, 2, 6])

    loader = DataLoader(
        TensorDataset(images, targets),
        batch_size=4,
    )

    weights = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    )

    device = torch.device("cpu")
    prepared = engine._prepare_images(images, device)

    with torch.no_grad():
        expected_logits = model(prepared)

    expected_loss = torch.nn.functional.cross_entropy(
        expected_logits,
        targets,
        weight=weights,
    ).item()

    result = engine._run_validation(
        model,
        loader,
        device,
        weights,
        False,
    )

    assert result["val_loss_weighted"] == pytest.approx(
        expected_loss,
        rel=1e-6,
    )

# ---------------------------------------------------------
# Gradient and loss tests
# ---------------------------------------------------------

def test_gradient_clipping_is_applied(
    synthetic_setup,
    monkeypatch,
):
    model, train_loader, val_loader, weights = synthetic_setup

    original_clip = torch.nn.utils.clip_grad_norm_
    observed = {"calls": 0, "max_norm": None}

    def checked_clip(parameters, max_norm, *args, **kwargs):
        parameters = list(parameters)

        assert any(
            parameter.grad is not None
            for parameter in parameters
        )

        observed["calls"] += 1
        observed["max_norm"] = max_norm

        result = original_clip(
            parameters,
            max_norm,
            *args,
            **kwargs,
        )

        post_clip_norm = torch.sqrt(
            sum(
                parameter.grad.detach().norm(2) ** 2
                for parameter in parameters
                if parameter.grad is not None
            )
        )

        assert post_clip_norm.item() <= max_norm + 1e-6

        return result

    monkeypatch.setattr(
        torch.nn.utils,
        "clip_grad_norm_",
        checked_clip,
    )

    engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=1,
        amp=False,
    )

    assert observed["calls"] == len(train_loader)
    assert observed["max_norm"] == pytest.approx(1.0)

def test_training_loss_is_calculated_in_fp32(
    synthetic_setup,
    monkeypatch,
):
    model, train_loader, val_loader, weights = synthetic_setup

    original_cross_entropy = engine.F.cross_entropy
    observed_dtypes = []

    def checked_cross_entropy(input, target, *args, **kwargs):
        observed_dtypes.append(input.dtype)
        return original_cross_entropy(
            input,
            target,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        engine.F,
        "cross_entropy",
        checked_cross_entropy,
    )

    engine.train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        architecture="resnet50",
        strategy="FE",
        class_weights=weights,
        device="cpu",
        epochs=1,
        amp=False,
    )

    assert observed_dtypes
    assert all(dtype == torch.float32 for dtype in observed_dtypes)

# ---------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------

def test_invalid_strategy_is_rejected(synthetic_setup):
    model, train_loader, val_loader, weights = synthetic_setup

    with pytest.raises(ValueError):
        engine.train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            architecture="resnet50",
            strategy="INVALID",
            class_weights=weights,
            device="cpu",
        )

def test_invalid_class_weight_shape_is_rejected(synthetic_setup):
    model, train_loader, val_loader, _ = synthetic_setup

    with pytest.raises(ValueError):
        engine.train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            architecture="resnet50",
            strategy="FE",
            class_weights=torch.ones(5),
            device="cpu",
        )

def test_non_positive_class_weights_are_rejected(synthetic_setup):
    model, train_loader, val_loader, _ = synthetic_setup
    weights = torch.ones(7)
    weights[0] = 0

    with pytest.raises(ValueError):
        engine.train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            architecture="resnet50",
            strategy="FE",
            class_weights=weights,
            device="cpu",
        )

def test_test_loader_is_not_part_of_engine_interface():
    parameters = inspect.signature(
        engine.train_model
    ).parameters

    assert "test_loader" not in parameters

def test_fixed_epoch_budget_defaults():
    assert engine.EPOCH_BUDGETS == {
        "FE": 15,
        "PFT": 25,
        "FFT": 30,
    }