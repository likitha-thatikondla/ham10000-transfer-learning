import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from htl.data.dataset import HAM10000Dataset
from htl.data.normalization import IMAGENET_MEAN, IMAGENET_STD
from htl.eval import evaluator, protocol, source_tree
from htl.eval.artifacts import read_logits, validate_membership, write_json, write_logits
from htl.eval.metrics import Predictions, compute_metrics
from htl.train import engine
from htl.train.checkpoint import CHECKPOINT_VERSION, compute_config_hash, save_checkpoint_atomic, selected_checkpoint
from htl.train.completion import METRIC_COLUMNS, finalize_run, run_status
from htl.utils.constants import CLASS_NAMES
from htl.utils.hashing import sha256_file


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(0.8)
        self.head = nn.Linear(3, 7)
        self.batch_sizes = []

    def forward(self, images):
        assert not self.training and not torch.is_grad_enabled()
        assert images[0, 0, 0, 0].item() == pytest.approx(-IMAGENET_MEAN[0] / IMAGENET_STD[0])
        self.batch_sizes.append(len(images))
        return self.head(self.dropout(images.mean(dim=(2, 3))))


def _create_tree(root, reverse=False, ending=b"\n"):
    packages = reversed(source_tree.COVERED) if reverse else source_tree.COVERED
    for package in packages:
        folder = root / package
        folder.mkdir(parents=True)
        files = ("z.py", "a.py") if reverse else ("a.py", "z.py")
        for name in files:
            (folder / name).write_bytes(b"sample = 1" + ending)


@pytest.fixture
def setup_run(tmp_path, monkeypatch):
    def setup(n=7):
        root = tmp_path / "repo"
        _create_tree(root)
        monkeypatch.setattr(source_tree, "_git_info", lambda _: ("a" * 40, True))
        reports = tmp_path / "reports"
        reports.mkdir()
        runs = tmp_path / "runs"
        run = runs / "fixture-fe"
        run.mkdir(parents=True)
        manifest, cache, index = (tmp_path / name for name in ("split.csv", "cache.npy", "index.csv"))
        labels = np.arange(n) % 7
        ids = [f"val-{i:03}" for i in range(n)]
        lesions = [f"les-{i:03}" for i in range(n)]
        fields = ["image_id", "lesion_id", "dx", "label", "split"]
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows((image, lesion, CLASS_NAMES[label], label, "validation")
                             for image, lesion, label in zip(ids, lesions, labels, strict=True))
            writer.writerow(("held-out", "held-out-lesion", "akiec", 0, "test"))
        # Deliberately reverse cache order to exercise ID-based lookup.
        with index.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("row", "image_id"))
            writer.writerows(enumerate(["held-out", *reversed(ids)]))
        np.save(cache, np.zeros((n + 1, 224, 224, 3), dtype=np.uint8))
        models = []

        def build(architecture, strategy, *, pretrained):
            assert (architecture, strategy, pretrained) == ("resnet50", "FE", False)
            model = Tiny()
            models.append(model)
            return model

        monkeypatch.setattr(evaluator, "build_model", build)
        best_model = Tiny()
        with torch.no_grad():
            best_model.head.weight.zero_()
            best_model.head.bias.copy_(torch.arange(7, dtype=torch.float32))
        logits = np.tile(np.arange(7, dtype=np.float32), (n, 1))
        expected = compute_metrics(Predictions(logits, labels, ids, lesions)).scores
        config = {
            "architecture": "resnet50", "strategy": "FE", "amp_fp16": False,
            "classification": {"labels": CLASS_NAMES},
            "input": {"normalization": [IMAGENET_MEAN, IMAGENET_STD]},
            "model": {"type": f"{Tiny.__module__}.{Tiny.__qualname__}",
                      "state": [[key, list(value.shape), str(value.dtype)]
                                for key, value in best_model.state_dict().items()]},
            "schedule": {"epochs": 2},
            "run_config": {"kind": "synthetic", "split_sha256": sha256_file(manifest),
                           "cache_sha256": sha256_file(cache), "index_sha256": sha256_file(index)},
        }
        digest = compute_config_hash(config)
        history = [
            {"epoch": epoch, "train_loss_weighted": 1., "train_loss_unweighted": 1.,
             "val_loss_weighted": expected["nll"], "val_loss_unweighted": expected["nll"],
             "val_macro_f1": expected["macro_f1"], "val_balanced_accuracy": expected["balanced_accuracy"],
             "lr_head": 0.001, "lr_backbone": None, "epoch_seconds": 1., "peak_mem_mb": None,
             "is_best": epoch == 1}
            for epoch in (1, 2)
        ]
        last = {
            "checkpoint_version": CHECKPOINT_VERSION, "effective_config": config, "config_hash": digest,
            "epoch_completed": 2, "epochs": 2, "history": history, "best_epoch": 1,
            "best_model_state": best_model.state_dict(), "model_state": Tiny().state_dict(),
            "best_macro_f1": expected["macro_f1"], "best_val_ce": expected["nll"],
        }
        save_checkpoint_atomic(last, run / "last.pt")
        save_checkpoint_atomic(selected_checkpoint(last), run / "best.pt")
        write_json(run / "config.yaml", config)
        write_json(run / "env.json", {"config_hash": digest})
        with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(METRIC_COLUMNS)
            for row in history:
                writer.writerow([row["epoch"], 1., 1., expected["nll"], expected["nll"],
                                 expected["macro_f1"], expected["balanced_accuracy"], 0.001,
                                 None, 1., None, row["is_best"]])
        inputs = dict(manifest=manifest, cache=cache, index=index)
        gate = dict(**inputs, repo_root=root, runs_dir=runs, run_ids=[run.name])
        freeze = reports / protocol.FREEZE_NAME
        policy = dict(thresholds=dict.fromkeys(protocol.THRESHOLD_METRICS, 0.6),
                      amendments={f"A{i}": "pending" for i in range(1, 4)},
                      decisions={f"U{i}": "documented" for i in range(1, 12)},
                      comparisons=protocol.COMPARISONS)
        return run, inputs, gate, freeze, policy, last, models
    return setup


def _complete(case):
    run, inputs, _, _, _, last, _ = case
    evaluator.evaluate_validation(run, **inputs, workers=0, n_resamples=3)
    finalize_run(run, last["config_hash"], manifest_path=inputs["manifest"])


def _freeze(case):
    _complete(case)
    _, _, gate, freeze, policy, _, _ = case
    return protocol.write_freeze(freeze, **gate, **policy)


def test_eval_selected_weights_partial_batch_deterministic_and_roundtrip(setup_run):
    run, inputs, _, freeze, _, last, models = setup_run(129)
    hashes = {name: sha256_file(run / name) for name in ("best.pt", "last.pt", "metrics.csv")}
    first = evaluator.evaluate_validation(run, **inputs, workers=0, n_resamples=5)
    path = run / "val_logits.npz"
    before = path.read_bytes()
    second = evaluator.evaluate_validation(run, **inputs, workers=0, n_resamples=5)
    assert first == second and before == path.read_bytes()
    assert models[0].batch_sizes == [128, 1]
    assert all(not model.training for model in models)
    predictions = read_logits(path, 1)
    assert list(predictions.image_id) == [f"val-{i:03}" for i in range(129)]
    assert predictions.logits.dtype == np.float32
    np.testing.assert_array_equal(predictions.logits, np.tile(np.arange(7), (129, 1)))
    assert first["scores"]["macro_f1"] == last["best_macro_f1"]
    assert first["scores"]["nll"] == pytest.approx(last["best_val_ce"])
    assert json.loads((run / "val_metrics.json").read_text()) == second
    assert all(sha256_file(run / key) == digest for key, digest in hashes.items())
    assert not freeze.exists() and not (run / "test_logits.npz").exists()
    finalize_run(run, last["config_hash"], manifest_path=inputs["manifest"])
    assert run_status(run, last["config_hash"]) == "done"


@pytest.mark.parametrize("fault", ["missing", "unexpected", "duplicate", "label", "lesion"])
def test_prediction_membership_rejects_alignment_faults(fault):
    ids, lesions, labels = ["a", "b"], ["la", "lb"], [0, 1]
    if fault == "missing":
        ids, lesions, labels = ids[:1], lesions[:1], labels[:1]
    elif fault == "unexpected":
        ids[1] = "c"
    elif fault == "duplicate":
        ids[1] = "a"
    elif fault == "label":
        labels[1] = 2
    else:
        lesions[1] = "lc"
    with pytest.raises(ValueError, match="membership|differ|unique"):
        validate_membership(Predictions(np.zeros((len(ids), 7)), labels, ids, lesions),
                            {"a": ("la", 0), "b": ("lb", 1)})


@pytest.mark.parametrize("fault", ["config", "membership", "manifest", "selection"])
def test_finalization_cannot_bypass_config_or_manifest_and_selection_checks(setup_run, fault):
    run, inputs, _, _, _, last, _ = setup_run()
    evaluator.evaluate_validation(run, **inputs, workers=0, n_resamples=3)
    path = run / "val_logits.npz"
    if fault == "config":
        write_json(run / "config.yaml", last["effective_config"] | {"strategy": "FFT"})
    elif fault == "manifest":
        inputs["manifest"].write_bytes(inputs["manifest"].read_bytes() + b"\n")
    else:
        data = read_logits(path, 1)
        changed = (Predictions(data.logits, data.y_true, [f"wrong-{i}" for i in range(7)], data.lesion_id)
                   if fault == "membership"
                   else Predictions(3 * data.logits, data.y_true, data.image_id, data.lesion_id))
        write_logits(path, changed, 1)
    with pytest.raises(ValueError, match="hash mismatch|membership mismatch|differs from selected"):
        finalize_run(run, last["config_hash"], manifest_path=inputs["manifest"])
    assert (run / "last.pt").exists() and not (run / "DONE").exists()


@pytest.mark.parametrize("fault", ["wrong_weights", "incorrect_metric", "nan", "shape", "caller_identity"])
def test_evaluator_rejects_incompatible_selection_or_logits(setup_run, monkeypatch, fault):
    run, inputs, _, _, _, last, _ = setup_run()
    args = {}
    if fault in ("wrong_weights", "incorrect_metric"):
        if fault == "wrong_weights":
            last["best_model_state"] = {"invalid": torch.zeros(2)}
        else:
            last["best_macro_f1"] = 0.99
        save_checkpoint_atomic(last, run / "last.pt")
        save_checkpoint_atomic(selected_checkpoint(last), run / "best.pt")
    elif fault == "caller_identity":
        args["expected_config_hash"] = "f" * 64
    else:
        monkeypatch.setattr(Tiny, "forward",
                            lambda self, images: torch.full((len(images), 7 if fault == "nan" else 6), float("nan")))
    with pytest.raises(ValueError, match="structure|differs|finite"):
        evaluator.evaluate_validation(run, **inputs, **args, workers=0, n_resamples=3)
    assert not (run / "val_logits.npz").exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_t14_1_10_missing_freeze_rejects_before_dataset_construction(setup_run, monkeypatch, dry_run):
    _, _, gate, freeze, _, _, _ = setup_run()
    monkeypatch.setattr(evaluator, "HAM10000Dataset", lambda *a, **kw: pytest.fail("dataset constructed"))
    with pytest.raises(PermissionError, match="valid protocol"):
        evaluator.evaluate_test(freeze, **gate, dry_run=dry_run)


@pytest.mark.parametrize("field", ["manifest", "cache", "index", "config", "best"])
def test_t14_2_active_artifact_hashes_detect_corruption(setup_run, monkeypatch, field):
    case = setup_run()
    _freeze(case)
    run, inputs, gate, freeze, _, _, _ = case
    path = inputs[field] if field in inputs else run / {"config": "config.yaml", "best": "best.pt"}[field]
    if field == "config":
        document = json.loads(path.read_text())
        write_json(path, document | {"strategy": "FFT"})
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(evaluator, "HAM10000Dataset", lambda *a, **kw: pytest.fail("dataset constructed"))
    with pytest.raises(ValueError, match="hash|active"):
        evaluator.evaluate_test(freeze, **gate)
    assert not freeze.with_name(protocol.ACCESS_LOG).exists()


def test_t14_3_source_delta_diagnostics_and_git_only_provenance(setup_run, monkeypatch):
    case = setup_run()
    _freeze(case)
    _, _, gate, freeze, _, _, _ = case
    monkeypatch.setattr(source_tree, "_git_info", lambda _: ("b" * 40, False))
    with pytest.warns(UserWarning, match="Git commit differs"):
        assert protocol.authorize_test(freeze, **gate, dry_run=True) is None
    package = gate["repo_root"] / source_tree.COVERED[0]
    (package / "a.py").write_text("# changed\n")
    (package / "z.py").rename(package / "new.py")
    with pytest.raises(ValueError, match=r"Added: .*new.py.*Removed: .*z.py.*Modified: .*a.py"):
        protocol.authorize_test(freeze, **gate)


def test_t14_4_exact_run_list_and_done_directories(setup_run):
    case = setup_run()
    _freeze(case)
    run, _, gate, freeze, _, _, _ = case
    with pytest.raises(ValueError, match="Requested run list"):
        protocol.authorize_test(freeze, **(gate | {"run_ids": ["other"]}))
    extra = run.parent / "unexpected"
    extra.mkdir()
    (extra / "DONE").touch()
    with pytest.raises(ValueError, match="Unexpected"):
        protocol.authorize_test(freeze, **gate)
    (extra / "DONE").unlink()
    (run / "DONE").unlink()
    with pytest.raises(ValueError, match="Missing"):
        protocol.authorize_test(freeze, **gate)


def test_t14_5_8_9_log_precedes_dataset_and_first_occurs_once(setup_run, monkeypatch):
    case = setup_run()
    _freeze(case)
    run, _, gate, freeze, _, _, _ = case
    path = freeze.with_name(protocol.ACCESS_LOG)
    original = evaluator.HAM10000Dataset
    assert not (run / "test_logits.npz").exists()
    assert evaluator.evaluate_test(freeze, **gate, dry_run=True) == {}
    assert not path.exists()

    def dataset(*args, **kwargs):
        assert path.is_file()
        return original(*args, **kwargs)

    monkeypatch.setattr(evaluator, "HAM10000Dataset", dataset)
    for expected in ("first", "repeat"):
        report = evaluator.evaluate_test(freeze, **gate, workers=0, n_resamples=3)
        assert report[run.name]["image_count"] == 1
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert rows[-1]["invocation_kind"] == expected
        assert set(rows[-1]) == {"timestamp", "run_ids", "freeze_hash", "git_commit",
                                 "source_tree_hash", "invocation_kind"}
        assert rows[-1]["run_ids"] == [run.name]
        assert rows[-1]["freeze_hash"] == sha256_file(freeze)
        assert rows[-1]["source_tree_hash"] == json.loads(freeze.read_text())["source_tree"]["hash"]
    assert [row["invocation_kind"] for row in rows].count("first") == 1
    assert read_logits(run / "test_logits.npz", 1).image_id.tolist() == ["held-out"]


def test_t14_6_constructor_and_wrapped_training_loader_guard(setup_run):
    case = setup_run()
    _, inputs, gate, freeze, _, _, _ = case
    args = (inputs["cache"], inputs["index"], inputs["manifest"], "test")
    for permit in (None, True, "arbitrary"):
        with pytest.raises(PermissionError):
            HAM10000Dataset(*args, test_permit=permit)
    _freeze(case)
    permit = protocol.authorize_test(freeze, **gate)
    with pytest.raises(PermissionError):
        HAM10000Dataset(inputs["cache"], inputs["index"], freeze, "test", test_permit=permit)
    data = HAM10000Dataset(*args, test_permit=permit)
    loader = DataLoader(Subset(data, [0]))
    with pytest.raises(ValueError, match="received test"):
        engine.train_model(None, loader, loader, "resnet50", "FE", [1] * 7)


def test_t14_7_static_model_facing_construction_paths():
    root = Path(evaluator.__file__).resolve().parents[1]
    # Integrity and EDA tools read metadata or cache directly. This scan covers
    # model-facing dataset construction, with separate dynamic guard tests.
    constructors = []
    for folder in ("train", "models", "eval"):
        for path in (root / folder).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for call in ast.walk(tree):
                if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "HAM10000Dataset":
                    constructors.append((path.name, any(node.arg == "test_permit" for node in call.keywords)))
                    if path.name == "runner.py":
                        enclosing = [
                            loop for loop in ast.walk(tree) if isinstance(loop, ast.For)
                            and any(node is call for node in ast.walk(loop))
                        ]
                        assert len(enclosing) == 1
                        assert [pair.elts[0].value for pair in enclosing[0].iter.elts] == ["train", "validation"]
    assert sorted(constructors) == [("evaluator.py", True), ("runner.py", False)]


def test_failed_logging_blocks_test_dataset_and_output(setup_run, monkeypatch):
    case = setup_run()
    _freeze(case)
    run, _, gate, freeze, _, _, _ = case
    freeze.with_name(protocol.ACCESS_LOG).mkdir()
    monkeypatch.setattr(evaluator, "HAM10000Dataset", lambda *a, **kw: pytest.fail("dataset constructed"))
    with pytest.raises(OSError):
        evaluator.evaluate_test(freeze, **gate)
    assert not (run / "test_logits.npz").exists()


def test_t14_8_premature_test_artifact_prevents_freeze(setup_run):
    case = setup_run()
    _complete(case)
    run, _, gate, freeze, policy, _, _ = case
    (run / "test_logits.npz").touch()
    with pytest.raises(ValueError, match="Premature"):
        protocol.write_freeze(freeze, **gate, **policy)
    assert not freeze.exists()


def test_t14_11_13_14_hash_determinism_exclusions_and_byte_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(source_tree, "_git_info", lambda _: ("a" * 40, True))
    left, right = tmp_path / "left", tmp_path / "right"
    _create_tree(left, ending=b"\n")
    _create_tree(right, reverse=True, ending=b"\r\n")
    expected = source_tree.source_tree_identity(left)
    assert source_tree.source_tree_identity(right) == expected
    for name in ("docs", "notebooks", "tests", "configs"):
        (right / name).mkdir()
        (right / name / "ignored.py").touch()
    (right / "README").touch()
    folder = right / source_tree.COVERED[0]
    for name in source_tree.EXCLUDED:
        (folder / name).mkdir()
        (folder / name / "ignored.py").touch()
    for name in ("tmp.pyc", "tmp.pyo", ".DS_Store", "Thumbs.db"):
        (folder / name).touch()
    assert source_tree.source_tree_identity(right) == expected
    (folder / "a.py").write_bytes(b"sample = 1 \n")
    assert source_tree.source_tree_identity(right)["hash"] != expected["hash"]


@pytest.mark.parametrize("package", source_tree.COVERED)
@pytest.mark.parametrize("change", ["modify", "add", "delete", "rename"])
def test_t14_12_every_covered_package_is_sensitive(tmp_path, monkeypatch, package, change):
    monkeypatch.setattr(source_tree, "_git_info", lambda _: ("a" * 40, True))
    _create_tree(tmp_path)
    before = source_tree.source_tree_identity(tmp_path)
    item = tmp_path / package / "a.py"
    if change == "modify":
        item.write_text("changed")
    elif change == "add":
        item.with_name("new.py").touch()
    elif change == "delete":
        item.unlink()
    else:
        item.rename(item.with_name("new.py"))
    assert source_tree.source_tree_identity(tmp_path)["hash"] != before["hash"]


def test_t14_15_freeze_schema_self_check_and_no_overwrite(setup_run, monkeypatch):
    case = setup_run()
    _, _, gate, freeze, policy, _, _ = case
    original = protocol.source_tree_identity
    calls = []

    def compute(root):
        calls.append(root)
        return original(root)

    monkeypatch.setattr(protocol, "source_tree_identity", compute)
    record = _freeze(case)
    assert calls == [gate["repo_root"]] * 2
    assert record == json.loads(freeze.read_text())
    with pytest.raises(FileExistsError):
        protocol.write_freeze(freeze, **gate, **policy)
    for block in (None, record["source_tree"] | {"algorithm": "different"},
                  record["source_tree"] | {"file_count": 0}):
        write_json(freeze, record | {"source_tree": block})
        with pytest.raises(ValueError, match="source_tree"):
            protocol.authorize_test(freeze, **gate)


def test_failed_immediate_source_self_check_removes_new_freeze(setup_run, monkeypatch):
    case = setup_run()
    _complete(case)
    _, _, gate, freeze, policy, _, _ = case
    original = protocol.source_tree_identity

    def compute(root):
        if freeze.exists():
            (root / source_tree.COVERED[0] / "a.py").write_text("changed during freeze")
        return original(root)

    monkeypatch.setattr(protocol, "source_tree_identity", compute)
    with pytest.raises(ValueError, match="Source tree mismatch"):
        protocol.write_freeze(freeze, **gate, **policy)
    assert not freeze.exists()


def test_malformed_access_log_blocks_repeat(setup_run):
    case = setup_run()
    _freeze(case)
    _, _, gate, freeze, _, _, _ = case
    log = freeze.with_name(protocol.ACCESS_LOG)
    log.write_bytes(b'{"invocation_kind": "first"')
    with pytest.raises(ValueError, match="Incomplete test-access log"):
        protocol.authorize_test(freeze, **gate)
    assert log.read_bytes() == b'{"invocation_kind": "first"'
