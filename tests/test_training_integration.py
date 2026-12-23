import csv
import json
import shutil
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from htl.data.cache_builder import build_image_cache
from htl.data.splitter import create_split_manifest
from htl.eval.artifacts import read_logits, write_json
from htl.eval.metrics import compute_metrics
from htl.train import engine, runner
from htl.train.checkpoint import load_checkpoint
from htl.train.completion import METRIC_COLUMNS, run_status
from htl.train.configuration import CONFIG_ROOT, oom_fallback, resolve_config, reviewed_golden
from htl.train.preflight import InputVerifier, PROJECT_PACKAGES, RunInputs, check_session
from htl.train.runner import RunRequest, run_queue
from htl.utils.constants import CLASS_NAMES


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fixture_inputs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthetic-images")
    images = folder / "images"
    images.mkdir()
    rng = np.random.default_rng(13)
    records = []
    for label, name in enumerate(CLASS_NAMES):
        for lesion in range(14):
            token = f"synthetic-{name}-{lesion}"
            records.append({"image_id": token, "lesion_id": token, "dx": name})
            rgb = rng.integers(0, 110, size=(450, 600, 3), dtype=np.uint8)
            rgb[:, :, label % 3] += 45 + 10 * (label // 3)
            Image.fromarray(rgb).save(images / f"{token}.jpg")
    split = folder / "split.csv"
    data = folder / "data_manifest.json"
    cache = folder / "cache.npy"
    index = folder / "index.csv"
    write_json(data, {"kind": "synthetic", "fixture_id": "smoke"})
    create_split_manifest(pd.DataFrame(records), split, initial_seed=42, max_attempts=100)
    build_image_cache(split, [images], cache, index, resolution=32)
    return RunInputs(data, split, cache, index)


def _request(inputs):
    return RunRequest("efficientnet_b0", "FE", "smoke", inputs, "smoke")


def _single(inputs, output):
    records = run_queue([_request(inputs)], output, repository=ROOT)
    return records[0], output / records[0]["run_id"]


@pytest.mark.parametrize("model", ["resnet50", "densenet121", "efficientnet_b0"])
@pytest.mark.parametrize("strategy", ["FE", "PFT", "FFT"])
def test_t17_1_resolved_e0_matches_independent_golden(model, strategy):
    golden = reviewed_golden()
    expected = golden["base"] | golden["models"][model] | golden["strategies"][strategy.lower()] | golden["experiments"]["e0"]
    assert resolve_config(model, strategy) == expected


def test_t17_2_unlogged_spec_change_and_wrong_type_fail(tmp_path):
    shutil.copytree(CONFIG_ROOT, tmp_path, dirs_exist_ok=True)
    copy = json.loads((tmp_path / "golden.json").read_text())
    copy["base"]["train"]["batch_size"] = 32
    write_json(tmp_path / "golden.json", copy)
    with pytest.raises(ValueError, match="change-log"):
        resolve_config("resnet50", "FE", root=tmp_path)
    shutil.copyfile(CONFIG_ROOT / "golden.json", tmp_path / "golden.json")
    e0 = tmp_path / "experiments/e0.yaml"
    layer = json.loads(e0.read_text())
    write_json(e0, layer | {"seed": "42"})
    with pytest.raises(ValueError, match="reviewed specification"):
        resolve_config("resnet50", "FE", root=tmp_path)
    write_json(e0, layer | {"epochs": 2})
    with pytest.raises(ValueError, match="reviewed specification"):
        resolve_config("resnet50", "FE", root=tmp_path)


def test_run_production_blocked_before_artifacts(fixture_inputs, tmp_path):
    request = RunRequest("resnet50", "FE", "e0", fixture_inputs)
    assert runner.resolve_queue([request])[0][0] == "resnet50-fe-lr1e-3-s42"
    with pytest.raises(ValueError, match="unique"):
        runner.resolve_queue([request, request])
    with pytest.raises(PermissionError, match="M1"):
        run_queue([request], tmp_path / "queue", repository=ROOT)
    assert not (tmp_path / "queue").exists()


def test_resolved_synthetic_geometry_cannot_override_runtime(fixture_inputs, tmp_path, monkeypatch):
    create = runner.create_dataloader

    def wrong_batch(dataset, split, **options):
        return create(dataset, split, **(options | {"batch_size": 4}))

    monkeypatch.setattr(runner, "create_dataloader", wrong_batch)
    with pytest.raises(ValueError, match="loader differs from resolved"):
        _single(fixture_inputs, tmp_path)
    state = json.loads((tmp_path / "experiment_queue.json").read_text())[0]
    assert state["status"] == "failed"
    assert not list(tmp_path.glob("*/last.pt")) and not list(tmp_path.glob("*/DONE"))


def test_verified_cache_reuse_and_invalidation(fixture_inputs, tmp_path, monkeypatch):
    import htl.train.preflight as preflight

    cache = tmp_path / "copy.npy"
    shutil.copyfile(fixture_inputs.cache, cache)
    copied = RunInputs(fixture_inputs.data_manifest, fixture_inputs.split, cache, fixture_inputs.index)
    original = preflight.sha256_file
    cache_hashes = []

    def track(path):
        if Path(path) == cache:
            cache_hashes.append(path)
        return original(path)

    monkeypatch.setattr(preflight, "sha256_file", track)
    verifier = InputVerifier(ROOT)
    config = resolve_config("efficientnet_b0", "FE", "smoke")
    receipt = verifier.verify(config, copied, "smoke")
    verifier.verify(config, copied, "smoke")
    receipt.verify_evaluation(copied.split, cache, copied.index, receipt.identity())
    assert len(cache_hashes) == 1
    cache.touch()
    with pytest.raises(ValueError, match="Verified file changed"):
        receipt.verify_evaluation(copied.split, cache, copied.index, receipt.identity())
    with pytest.raises(ValueError, match="Verified file changed"):
        verifier.verify(config, copied, "smoke")


@pytest.mark.parametrize("fault", ["dtype", "order", "label"])
def test_preflight_rejects_incompatible_active_artifacts(fixture_inputs, tmp_path, fault):
    copied = {}
    for key, value in vars(fixture_inputs).items():
        if value is not None:
            copied[key] = tmp_path / value.name
            shutil.copyfile(value, copied[key])
    if fault == "dtype":
        np.save(copied["cache"], np.load(copied["cache"]).astype(np.float32))
    else:
        file = copied["index" if fault == "order" else "split"]
        df = pd.read_csv(file)
        column = "row" if fault == "order" else "label"
        df.loc[0, column] += 1
        df.to_csv(file, index=False)
    config = resolve_config("efficientnet_b0", "FE", "smoke")
    with pytest.raises(ValueError, match="shape or dtype|row order or fixed class"):
        InputVerifier(ROOT).verify(config, RunInputs(**copied), "smoke")


def test_colab_preflight_resource_and_lock_rejections(tmp_path, monkeypatch):
    lock = tmp_path / "requirements.lock"
    lines = [f"{name}==1.0" for name in sorted(PROJECT_PACKAGES)]
    lock.write_text("\n".join(lines))
    environment = {"cuda_available": True, "gpu_name": "Tesla T4", "pip_freeze": lines}
    space = {"drive": 4_000_000_000, "local": 900}
    monkeypatch.setattr("htl.train.preflight.shutil.disk_usage", lambda path: SimpleNamespace(free=space[path]))
    args = dict(device="cuda:0", lock_path=lock, drive_dir="drive", local_dir="local",
                cache_bytes=600, local_margin_bytes=300)
    assert check_session(environment, **args)["t4_timing_comparable"]
    with pytest.raises(ValueError, match="CUDA device"):
        check_session(environment, **(args | {"device": "cpu"}))
    with pytest.raises(ValueError, match="lock mismatch"):
        check_session(environment | {"pip_freeze": []}, **args)
    space["local"] -= 1
    with pytest.raises(ValueError, match="Local free space"):
        check_session(environment, **args)
    space["drive"] = 0
    with pytest.raises(ValueError, match="Drive free space"):
        check_session(environment, **args)


def test_t10_10_oom_only_clean_restart_preserves_lrs_and_records_bn_change():
    config = resolve_config("densenet121", "FFT")
    error = torch.cuda.OutOfMemoryError("CUDA out of memory. Injected allocator failure.")
    fallback = oom_fallback(config, error, device="cuda", committed_epochs=0)
    assert config["train"]["batch_size"] == 64 and fallback["train"]["batch_size"] == 32
    assert fallback["optimizer"] == config["optimizer"]
    assert fallback["train"]["accumulation"] == 1
    assert fallback["batch_fallback"] == {
        "reason": "cuda_out_of_memory", "original_batch": 64, "effective_batch": 32,
        "bn_batch_size_changed": True,
    }
    with pytest.raises(ValueError, match="cannot resume"):
        oom_fallback(config, error, device="cuda", committed_epochs=1)
    with pytest.raises(ValueError, match="qualifying"):
        oom_fallback(config, RuntimeError("out of memory"), device="cuda", committed_epochs=0)
    with pytest.raises(ValueError, match="qualifying"):
        oom_fallback(resolve_config("efficientnet_b0", "FE", "smoke"), error, device="cpu", committed_epochs=0)


def test_t10_full_cpu_smoke_and_t09_6_skip_with_eval_only_recovery(fixture_inputs, tmp_path, monkeypatch):
    start = perf_counter()
    lr = []
    original_schedule = engine._set_iteration_lrs
    original_eval = runner.evaluate_validation

    def schedule(optimizer, step, total, warmup):
        original_schedule(optimizer, step, total, warmup)
        lr.append((step, optimizer.param_groups[0]["lr"]))

    monkeypatch.setattr(engine, "_set_iteration_lrs", schedule)
    monkeypatch.setattr(runner, "evaluate_validation",
                        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("interrupted before validation artifact")))
    with pytest.raises(RuntimeError, match="before validation"):
        _single(fixture_inputs, tmp_path)
    run_dir, = tmp_path.glob("synthetic-*")
    retained_checkpoint = (run_dir / "last.pt").read_bytes()
    last = load_checkpoint(run_dir / "last.pt")
    assert last["epoch_completed"] == 2 and not (run_dir / "DONE").exists()
    steps = last["effective_config"]["train_loader"]["batches"]
    assert last["global_step"] == steps * 2 == len(lr)
    assert [step for step, _ in lr] == list(range(steps * 2))
    assert lr[0][1] == pytest.approx(1e-5) and lr[steps - 1][1] == pytest.approx(1e-3)
    assert lr[-1][1] == 0
    expected_lr = 0.001 * np.r_[
        np.linspace(0.01, 1, steps), 0.5 * (1 + np.cos(np.linspace(0, np.pi, steps)))
    ]
    np.testing.assert_allclose([value for _, value in lr], expected_lr, rtol=0, atol=1e-17)
    assert last["best_epoch"] == max(last["history"], key=lambda row: (
        row["val_macro_f1"], -row["val_loss_unweighted"]
    ))["epoch"]
    seed = torch.random.get_rng_state()
    torch.manual_seed(42)
    initial = runner.build_model("efficientnet_b0", "FE", pretrained=False).state_dict()
    torch.random.set_rng_state(seed)
    assert not torch.equal(initial["classifier.1.weight"], last["model_state"]["classifier.1.weight"])
    assert torch.equal(initial["features.0.0.weight"], last["model_state"]["features.0.0.weight"])
    monkeypatch.setattr(runner, "train_model", lambda *a, **kw: pytest.fail("unexpected retraining"))
    monkeypatch.setattr(runner, "build_model", lambda *a, **kw: pytest.fail("training model constructed"))
    monkeypatch.setattr(runner, "evaluate_validation", original_eval)
    record, _ = _single(fixture_inputs, tmp_path)
    assert record["action"] == "finalized" and not (run_dir / "last.pt").exists()
    assert set(item.name for item in run_dir.iterdir()) == {
        "DONE", "best.pt", "val_logits.npz", "val_metrics.json", "config.yaml", "env.json", "metrics.csv",
    }
    with (run_dir / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and tuple(rows[0]) == METRIC_COLUMNS
    pred = read_logits(run_dir / "val_logits.npz", last["best_epoch"])
    assert pred.logits.shape[1] == 7 and np.isfinite(pred.logits).all()
    assert set(pred.image_id).isdisjoint(
        pd.read_csv(fixture_inputs.split).query("split != 'validation'")["image_id"]
    )
    measured = compute_metrics(pred).scores
    assert measured["macro_f1"] == pytest.approx(last["best_macro_f1"])
    assert measured["nll"] == pytest.approx(last["best_val_ce"], abs=1e-5)
    assert run_status(run_dir, last["config_hash"]) == "done"
    monkeypatch.setattr(runner, "evaluate_validation", lambda *a, **kw: pytest.fail("unexpected evaluation"))
    (run_dir / "last.pt").write_bytes(retained_checkpoint)
    assert _single(fixture_inputs, tmp_path)[0]["action"] == "skipped"
    assert not (run_dir / "last.pt").exists()
    wall = perf_counter() - start
    assert wall < 300
    print(f"P2.9 steps={steps} per epoch, best epoch={last['best_epoch']}, validation rows={len(pred.y_true)}, wall={wall:.2f}s")
    print("P2.9 epochs:", [(row["epoch"], row["train_loss_weighted"], row["val_loss_unweighted"],
                            row["val_macro_f1"]) for row in last["history"]])
    print("P2.9 artifacts:", sorted(item.name for item in run_dir.iterdir()))


def test_runner_resumes_first_epoch_and_t13_1_matches_independent_run(fixture_inputs, tmp_path, monkeypatch):
    plain, a = _single(fixture_inputs, tmp_path / "plain")
    assert plain["action"] == "trained"
    repeated, c = _single(fixture_inputs, tmp_path / "duplicate")
    assert repeated["action"] == "trained"
    original = engine.save_checkpoint_atomic

    def interrupt(payload, path):
        original(payload, path)
        if path.name == "last.pt":
            raise OSError("injected epoch interruption")

    with monkeypatch.context() as changes:
        changes.setattr(engine, "save_checkpoint_atomic", interrupt)
        with pytest.raises(OSError, match="injected epoch"):
            _single(fixture_inputs, tmp_path / "resumed")
    b, = (tmp_path / "resumed").glob("synthetic-*")
    assert load_checkpoint(b / "last.pt")["epoch_completed"] == 1
    resumed, b = _single(fixture_inputs, tmp_path / "resumed")
    assert resumed["action"] == "resumed"
    best_a, best_b = (load_checkpoint(path / "best.pt") for path in (a, b))
    assert best_a["epoch"] == best_b["epoch"]
    torch.testing.assert_close(best_a["model_state"], best_b["model_state"], rtol=0, atol=0)
    np.testing.assert_array_equal(read_logits(a / "val_logits.npz", best_a["epoch"]).logits,
                                  read_logits(b / "val_logits.npz", best_b["epoch"]).logits)
    best_c = load_checkpoint(c / "best.pt")
    assert best_c["epoch"] == best_a["epoch"]
    torch.testing.assert_close(best_a["model_state"], best_c["model_state"], rtol=0, atol=0)
    np.testing.assert_array_equal(read_logits(a / "val_logits.npz", best_a["epoch"]).logits,
                                  read_logits(c / "val_logits.npz", best_c["epoch"]).logits)


def test_queue_abandoned_lock_and_corrupted_done_fail_safely(fixture_inputs, tmp_path):
    record, run = _single(fixture_inputs, tmp_path)
    lock = run / ".run.lock"
    lock.write_text("abandoned writer")
    with pytest.raises(RuntimeError, match="abandoned lock"):
        _single(fixture_inputs, tmp_path)
    assert lock.exists()
    lock.unlink()
    (run / "metrics.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="DONE artifact hashes"):
        _single(fixture_inputs, tmp_path)
    queue = json.loads((tmp_path / "experiment_queue.json").read_text())
    assert queue[0]["status"] == "failed" and queue[0]["run_id"] == record["run_id"]
    assert (run / "DONE").exists() and not (run / "last.pt").exists()
