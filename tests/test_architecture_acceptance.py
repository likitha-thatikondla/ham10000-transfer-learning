import hashlib
from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision import models

from htl.models.factory import ARCHITECTURES, STRATEGIES, build_model, set_training_mode
from htl.train.configuration import resolve_config
from htl.train.optimizer import build_optimizer
from htl.utils.hashing import sha256_file
from htl.utils.paths import is_link


TRD_COUNTS = {"resnet50": 23_500_000, "densenet121": 7_000_000, "efficientnet_b0": 4_000_000}


def _digest(param):
    return hashlib.sha256(param.detach().numpy().tobytes()).digest()


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_t06_7_t07_5_6_actual_architecture_three_steps(architecture, strategy):
    torch.manual_seed(42)
    model = build_model(architecture, strategy, pretrained=False)
    set_training_mode(model, architecture, strategy)
    optimizer = build_optimizer(model, architecture, strategy)
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    assert total == pytest.approx(TRD_COUNTS[architecture], rel=0.02)
    head = model.fc if architecture == "resnet50" else model.classifier
    head_count = sum(param.numel() for param in head.parameters())
    backbone_fraction = (trainable - head_count) / (total - head_count)
    if architecture == "resnet50" and strategy == "PFT":
        assert 0.55 <= backbone_fraction <= 0.70
    before = {name: _digest(param) for name, param in model.named_parameters()}
    optimized = [id(param) for group in optimizer.param_groups for param in group["params"]]
    assert len(set(optimized)) == len(optimized)
    assert set(optimized) == {id(param) for param in model.parameters() if param.requires_grad}
    bn = {
        name: (layer, layer.running_mean.clone(), layer.running_var.clone(), layer.num_batches_tracked.clone())
        for name, layer in model.named_modules() if isinstance(layer, nn.BatchNorm2d)
    }
    assert bn
    if strategy == "PFT":
        assert any(layer.training for layer, *_ in bn.values()) and any(not layer.training for layer, *_ in bn.values())
    for step in range(3):
        x = 1.0 + torch.randn(2, 3, 64, 64)
        y = torch.tensor([step, step + 3])
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    updates = []
    for name, param in model.named_parameters():
        changed = _digest(param) != before[name]
        if param.requires_grad:
            updates.append(changed)
        else:
            assert not changed, name
    assert any(updates)
    for name, (layer, mean, var, count) in bn.items():
        if layer.training:
            assert not torch.equal(layer.running_mean, mean), name
            assert not torch.equal(layer.running_var, var), name
            assert torch.equal(layer.num_batches_tracked, count + 3), name
        else:
            assert torch.equal(layer.running_mean, mean), name
            assert torch.equal(layer.running_var, var), name
            assert torch.equal(layer.num_batches_tracked, count), name
    print(f"{architecture} {strategy} total={total} trainable={trainable} "
          f"trainable_fraction={trainable/total:.6f} backbone_fraction={backbone_fraction:.6f}")


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_t07_7_fe_features_before_dropout_are_identical(architecture):
    torch.manual_seed(42)
    model = build_model(architecture, "FE", pretrained=False)
    set_training_mode(model, architecture, "FE")
    head = model.fc if architecture == "resnet50" else model.classifier
    assert head.training and head[0].training
    features = []
    handle = head[0].register_forward_pre_hook(lambda _, args: features.append(args[0].detach().clone()))
    inputs = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        model(inputs)
        model(inputs)
    handle.remove()
    assert len(features) == 2 and torch.equal(*features)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_t25_1_3_cached_weight_hash_strict_load_and_backbone_identity(architecture):
    spec = resolve_config(architecture, "FE")["weights"]
    path = Path(torch.hub.get_dir()) / "checkpoints" / spec["filename"]
    if not path.is_file():
        pytest.skip("V1 weight cache absent; this test never downloads it.")
    assert sha256_file(path) == spec["sha256"]
    enum_name, member = spec["enum"].split(".")
    weights = getattr(getattr(models, enum_name), member)
    reference = getattr(models, architecture)(weights=weights)
    restored = build_model(architecture, "FE", weights_path=path)
    random = build_model(architecture, "FE", pretrained=False)
    prefix = "fc." if architecture == "resnet50" else "classifier."
    wanted = {name: tensor for name, tensor in reference.state_dict().items() if not name.startswith(prefix)}
    actual = {name: tensor for name, tensor in restored.state_dict().items() if not name.startswith(prefix)}
    torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    assert any(not torch.equal(tensor, random.state_dict()[name]) for name, tensor in actual.items())


def test_legacy_path_junction_detection():
    class LegacyPath:
        def is_symlink(self):
            return False

        def lstat(self):
            from types import SimpleNamespace

            return SimpleNamespace(st_reparse_tag=0xA0000003)

    assert is_link(LegacyPath())
