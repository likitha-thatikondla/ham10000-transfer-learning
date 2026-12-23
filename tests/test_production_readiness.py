import math
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from htl.eval.artifacts import write_json, write_logits
from htl.eval.metrics import Predictions
from htl.eval.source_tree import COVERED, source_tree_identity
from htl.models.factory import ARCHITECTURES, STRATEGIES
from htl.train import runner
from htl.train.authorization import ProductionSession, admit_run, runtime_preflight
from htl.train.checkpoint import (
    CHECKPOINT_VERSION, capture_rng_state, compute_config_hash, load_checkpoint, restore_rng_state,
    restore_training_state, save_checkpoint_atomic, selected_checkpoint, validate_config_hash,
    validate_precision_state, validate_rng_state,
)
from htl.train.configuration import check_resolved, oom_fallback, resolve_config, run_id
from htl.train.identity import determinism_identity
from htl.train.preflight import PROJECT_PACKAGES, RunInputs
from htl.train.preflight import InputVerifier
from htl.utils.hashing import sha256_file


class Receipt:
    weights = (1.0,) * 7
    training_counts = (100,) * 7

    def __init__(self, paths, source):
        for name in ("data_manifest", "split", "cache", "index", "weight"):
            path = getattr(paths, name)
            setattr(self, name, SimpleNamespace(path=path, sha256=sha256_file(path)))
        self.source = source

    def identity(self):
        return {
            "data_manifest_sha256": self.data_manifest.sha256, "split_sha256": self.split.sha256,
            "cache_sha256": self.cache.sha256, "index_sha256": self.index.sha256,
            "pretrained_weight_sha256": self.weight.sha256, "source_tree_sha256": self.source,
        }

    def require_current(self):
        pass

    def provenance_record(self):
        return {"manifest_licence_status": "PENDING_VERIFICATION"}


@pytest.fixture
def launch(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    for name in COVERED:
        folder = repo / name
        folder.mkdir(parents=True)
        (folder / "fixture.py").write_text("fixture = True\n")
    monkeypatch.setattr("htl.eval.source_tree._git_info", lambda _: ("a" * 40, False))
    manifest = source_tree_identity(repo)
    source = manifest["hash"]
    drive, local = tmp_path / "drive", tmp_path / "local"
    drive.mkdir()
    local.mkdir()
    paths = RunInputs(*(local / name for name in ("data.json", "split.csv", "cache.npy", "index.csv", "v1.pth")))
    for path in (paths.data_manifest, paths.cache, paths.index, paths.weight):
        path.write_text("fictional launch fixture")
    paths.split.write_text("image_id,lesion_id,label,split\na,lesion,0,validation\n")
    receipt = Receipt(paths, source)
    request = runner.RunRequest("resnet50", "FE", "e0", paths)
    config = resolve_config("resnet50", "FE")
    name = run_id(config)
    lock = tmp_path / "lock.txt"
    pins = [f"{key}==1.0" for key in sorted(PROJECT_PACKAGES)]
    lock.write_text("\n".join(pins))
    versions = dict.fromkeys(("pytorch", "torchvision", "numpy", "pillow", "pandas", "scikit_learn"), "1.0")
    versions.update(python="3.13.16", cuda="13.0", cudnn=93000)
    env = {"versions": versions, "cuda_available": True, "gpu_name": "Fixture T4",
           "host_ram_bytes": 12_000_000_000, "host_ram_available_bytes": 8_000_000_000,
           "pip_freeze": pins, "git_commit": "a" * 40, "git_dirty": False, "vcpu_count": 2}
    monkeypatch.setattr("htl.train.preflight.capture_environment", lambda: deepcopy(env))
    monkeypatch.setattr("htl.train.preflight.InputVerifier.verify", lambda *_: receipt)
    monkeypatch.setattr("htl.train.preflight.shutil.disk_usage", lambda _: SimpleNamespace(free=8_000_000_000))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="Fixture T4"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (10_000_000_000, 15_000_000_000))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    approval = {
        "version": 1, "approval_ref": "fictional operator fixture",
        "checkout_commit": "a" * 40, "source_tree_sha256": source,
        "source_tree": manifest,
        "m1": {"status": "formal_disposition", "reference": "fictional M1 record"},
        "source_review_ref": "fictional source/licence/citation review",
        "runtime_review_ref": "fictional runtime review",
        "runtime": {"lock_sha256": sha256_file(lock), "python": versions["python"],
                    "cuda": versions["cuda"], "cudnn": versions["cudnn"], "gpu_name": env["gpu_name"]},
        "runs": {name: {"config_hash": compute_config_hash(config), **receipt.identity()}},
    }
    session = ProductionSession(tmp_path / "approval.json", lock, drive, local, 1024)
    write_json(session.approval, approval)
    return SimpleNamespace(repo=repo, drive=drive, local=local, session=session, config=config, name=name,
                           approval=approval, request=request, receipt=receipt, environment=env,
                           out=drive / "runs", run=drive / "runs" / name)


def _queue(fixture):
    return runner.run_queue([fixture.request], fixture.out, repository=fixture.repo, production=fixture.session)


def _commit(config, directory, metadata, *, completed=None):
    epochs = config["epochs"]
    completed = epochs if completed is None else completed
    batch = config["train"]["batch_size"]
    steps = 700 // batch
    metrics = {
        "train_loss_weighted": 1., "train_loss_unweighted": 1., "val_loss_weighted": math.log(7),
        "val_loss_unweighted": math.log(7), "val_macro_f1": 1 / 7, "val_balanced_accuracy": 1.,
        "lr_head": 1e-3, "lr_backbone": None, "epoch_seconds": 1., "peak_mem_mb": 1.,
    }
    effective = {
        "run_config": metadata, "runtime": {
            "python": "3.13.16", "versions": {"torch": "1.0"}, "gpu": "Fixture T4",
            "cuda_build": "13.0", "cudnn": 93000, "cuda_devices": 1,
        },
        "device": "cuda:0", "amp_fp16": True, "channels_last": True,
        "determinism": determinism_identity(),
        "train_loader": {"batch_size": batch}, "schedule": {"epochs": epochs, "steps_per_epoch": steps},
    }
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION, "effective_config": effective,
        "config_hash": compute_config_hash(effective), "epochs": epochs, "epoch_completed": completed,
        "history": [metrics | {"epoch": i, "is_best": i == 1} for i in range(1, completed + 1)],
        "best_epoch": 1, "best_macro_f1": 1 / 7, "best_val_ce": math.log(7),
        "best_model_state": {"parameter": torch.ones(1)},
        "warmup_steps": steps, "total_steps": epochs * steps, "global_step": completed * steps,
        "total_scaler_skips": 0,
        "scaler_state": {"scale": 128., "growth_factor": 2., "backoff_factor": .5,
                         "growth_interval": 2000, "_growth_tracker": 3},
    }
    save_checkpoint_atomic(checkpoint, directory / "last.pt")
    save_checkpoint_atomic(selected_checkpoint(checkpoint), directory / "best.pt")


def _mock_evaluate(directory, *, source_check, **kwargs):
    source_check()
    predictions = Predictions(np.zeros((1, 7), dtype=np.float32), [0], ["a"], ["lesion"])
    write_logits(directory / "val_logits.npz", predictions, 1)


@pytest.mark.parametrize("field", ["m1", "checkout", "run", "config", "inputs", "lock", "source_ref"])
def test_production_approval_and_readiness_fail_before_output(launch, monkeypatch, field):
    def unexpected(*_, **__):
        pytest.fail("Training entered without valid readiness")

    monkeypatch.setattr(runner, "_train", unexpected)
    approval = launch.approval
    if field == "m1":
        approval["m1"]["status"] = "pending"
    elif field == "checkout":
        approval["checkout_commit"] = "b" * 40
    elif field == "run":
        approval["runs"] = {}
    elif field == "config":
        approval["runs"][launch.name]["config_hash"] = "f" * 64
    elif field == "inputs":
        approval["runs"][launch.name]["cache_sha256"] = "f" * 64
    elif field == "lock":
        launch.session.lock.write_text("different lock")
    else:
        approval["source_review_ref"] = ""
    write_json(launch.session.approval, approval)
    with pytest.raises(PermissionError):
        _queue(launch)
    assert not launch.out.exists()


def test_approval_json_alone_and_unjournaled_c6_cannot_admit_a_run(launch):
    with pytest.raises(PermissionError, match="verified runtime preflight"):
        admit_run(launch.approval, launch.name, launch.config, launch.config, launch.receipt)
    readiness = runtime_preflight(launch.approval, launch.session, InputVerifier(launch.repo),
                                 torch.device("cuda:0"), launch.receipt.cache.path)
    fallback = oom_fallback(launch.config, torch.cuda.OutOfMemoryError("CUDA out of memory. Fixture."),
                            device="cuda:0", committed_epochs=0)
    check_resolved(fallback)
    with pytest.raises(PermissionError, match="authorized C6"):
        admit_run(readiness, launch.name, launch.config, fallback, launch.receipt)
    invalid = deepcopy(fallback)
    invalid["train"]["batch_size"] = 16
    with pytest.raises(ValueError, match="reviewed configuration"):
        check_resolved(invalid)


@pytest.mark.parametrize("arch", ARCHITECTURES)
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_cuda_settings_and_offline_model_reach_existing_engine(launch, monkeypatch, arch, strategy):
    config = resolve_config(arch, strategy)
    name = run_id(config)
    # The in-memory receipt stands for a file already verified against the
    # recorded V1 digest. The fixture file itself is never loaded as a model.
    launch.receipt.weight.sha256 = config["weights"]["sha256"]
    launch.approval["runs"][name] = {"config_hash": compute_config_hash(config), **launch.receipt.identity()}
    readiness = runtime_preflight(launch.approval, launch.session, InputVerifier(launch.repo),
                                 torch.device("cuda:0"), launch.receipt.cache.path)
    grant = admit_run(readiness, name, config, config, launch.receipt)
    observed = {}
    monkeypatch.setattr(runner, "seed_everything", lambda seed: observed.update(seed=seed))
    monkeypatch.setattr(runner, "HAM10000Dataset",
                        lambda *args, **kwargs: (args[-1], kwargs["resolution"]))
    monkeypatch.setattr(runner, "create_dataloader", lambda dataset, split, **kw: (dataset, split, kw))

    def model(architecture, phase, **kw):
        assert (architecture, phase) == (arch, strategy)
        assert kw == {"pretrained": True, "weights_path": launch.receipt.weight.path}
        return "strictly loaded model"

    def train(model, training, validation, architecture, phase, weights, **kw):
        assert (model, architecture, phase) == ("strictly loaded model", arch, strategy)
        assert training == (("train", 224), "train",
                            {"batch_size": 64, "num_workers": 2, "seed": 42, "pin_memory": True})
        assert validation == (("validation", 224), "validation",
                              {"batch_size": 128, "num_workers": 2, "seed": 42, "pin_memory": True})
        assert kw["device"] == torch.device("cuda:0") and kw["amp"]
        assert kw["epochs"] == {"FE": 15, "PFT": 25, "FFT": 30}[strategy]
        assert kw["authorization"] is grant and kw["verified_inputs"] is launch.receipt
        observed["trained"] = True

    monkeypatch.setattr(runner, "build_model", model)
    monkeypatch.setattr(runner, "train_model", train)
    runner._train(config, launch.out / name, launch.receipt, {}, device=torch.device("cuda:0"),
                  authorization=grant, source_check=lambda: None)
    assert observed == {"seed": 42, "trained": True}


def test_authorized_queue_resume_finalize_and_skip(launch, monkeypatch):
    calls = []

    def train(config, directory, receipt, metadata, **kwargs):
        calls.append((directory / "last.pt").is_file())
        if len(calls) == 1:
            _commit(config, directory, metadata, completed=1)
            raise OSError("simulated interruption")
        assert load_checkpoint(directory / "last.pt")["epoch_completed"] == 1
        _commit(config, directory, metadata)

    monkeypatch.setattr(runner, "_train", train)
    with pytest.raises(OSError, match="interruption"):
        _queue(launch)
    def interrupted_evaluation(*_, **__):
        raise OSError("evaluation interrupted")

    monkeypatch.setattr(runner, "evaluate_validation", interrupted_evaluation)
    with pytest.raises(OSError, match="evaluation interrupted"):
        _queue(launch)
    assert not (launch.run / "DONE").exists()
    monkeypatch.setattr(runner, "evaluate_validation", _mock_evaluate)
    assert _queue(launch)[0]["action"] == "finalized"
    assert _queue(launch)[0]["action"] == "skipped"
    assert calls == [False, True]
    assert not (launch.run / "last.pt").exists()


@pytest.mark.parametrize("case", ["recover", "progress", "repeat", "cpu", "disk", "generic", "checkpoint"])
def test_production_oom_classification_restart_and_attempt_isolation(launch, monkeypatch, case):
    seen = []

    def train(config, directory, receipt, metadata, **kwargs):
        batch = config["train"]["batch_size"]
        seen.append(batch)
        assert not (directory / "last.pt").exists()
        if case == "cpu":
            raise torch.cuda.OutOfMemoryError("DefaultCPUAllocator out of memory")
        if case == "disk":
            raise OSError(28, "No space left on device")
        if case == "generic":
            raise RuntimeError("CUDA out of memory string without typed allocator exception")
        if case == "checkpoint":
            raise ValueError("Invalid checkpoint tensor shape or identity")
        if case == "progress":
            _commit(config, directory, metadata, completed=1)
        if batch == 64 or case == "repeat":
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Injected allocator failure.")
        assert config["optimizer"] == launch.config["optimizer"]
        assert config["epochs"] == launch.config["epochs"] and config["seed"] == launch.config["seed"]
        assert kwargs["authorization"].config_hash == compute_config_hash(config)
        _commit(config, directory, metadata)

    monkeypatch.setattr(runner, "_train", train)
    monkeypatch.setattr(runner, "evaluate_validation", _mock_evaluate)
    attempts = launch.out / "failed_attempts" / launch.name
    if case == "recover":
        assert _queue(launch)[0]["status"] == "done"
        assert seen == [64, 32]
        assert (attempts / "batch-64").is_dir()
        assert (launch.run / "DONE").is_file()
        assert _queue(launch)[0]["action"] == "skipped"
        checkpoint = load_checkpoint(launch.run / "best.pt")
        assert checkpoint["config_hash"] != compute_config_hash(launch.config)
        from htl.eval.artifacts import read_json

        details = read_json(launch.run / "env.json")["batch_fallback_details"]
        assert details["original_steps_per_epoch"] == 10
        assert details["effective_steps_per_epoch"] == 21
        assert details["original_optimizer_update_budget"] == 150
        assert details["effective_optimizer_update_budget"] == 315
        assert read_json(launch.run / "config.yaml")["schedule"]["steps_per_epoch"] == 21
    elif case in ("progress", "repeat"):
        with pytest.raises(RuntimeError, match="Explicit disposition"):
            _queue(launch)
        assert seen == ([64] if case == "progress" else [64, 32])
        if case == "progress":
            assert load_checkpoint(attempts / "batch-64" / "last.pt")["epoch_completed"] == 1
        else:
            assert (attempts / "batch-32").is_dir()
        with pytest.raises(RuntimeError, match="requires explicit disposition"):
            _queue(launch)
    else:
        with pytest.raises((OSError, RuntimeError, ValueError)):
            _queue(launch)
        assert seen == [64] and not attempts.exists()


@pytest.mark.parametrize("boundary", ["preflight", "before_training", "evaluation", "before_done", "inside_finalizer"])
def test_source_mutations_fail_at_execution_boundaries(launch, monkeypatch, boundary):
    source = launch.repo / COVERED[0] / "fixture.py"
    def mutate():
        source.write_text("modified = True\n")

    def train(config, directory, _, metadata, **kwargs):
        _commit(config, directory, metadata)

    def evaluate(directory, **kwargs):
        if boundary == "evaluation":
            mutate()
        _mock_evaluate(directory, **kwargs)
        if boundary == "before_done":
            mutate()

    monkeypatch.setattr(runner, "_train", train)
    monkeypatch.setattr(runner, "evaluate_validation", evaluate)
    if boundary == "preflight":
        mutate()
    if boundary == "before_training":
        def verify(*args):
            mutate()
            return launch.receipt
        monkeypatch.setattr("htl.train.preflight.InputVerifier.verify", verify)
    if boundary == "inside_finalizer":
        from htl.train import completion

        validate = completion.validate_saved_validation

        def mutate_after_validation(*args, **kwargs):
            validate(*args, **kwargs)
            mutate()
        monkeypatch.setattr(completion, "validate_saved_validation", mutate_after_validation)
    with pytest.raises((PermissionError, ValueError), match="Source tree mismatch|approved repository snapshot"):
        _queue(launch)
    assert not (launch.run / "DONE").exists()
    if boundary == "evaluation":
        assert not (launch.run / "val_logits.npz").exists()


def test_cuda_resume_state_serializes_and_loads_through_parameter_aware_api(tmp_path, monkeypatch):
    cuda_states = [torch.arange(4, dtype=torch.uint8)]
    restored = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: cuda_states)
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda state: restored.extend(state))
    train, val = torch.Generator().manual_seed(10), torch.Generator().manual_seed(11)
    state = capture_rng_state(train, val, include_cuda=True)
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION, "rng_state": state,
        "model_state": {"weight": torch.ones(1)}, "optimizer_state": {"state": {}, "param_groups": []},
        "scaler_state": {"scale": 128., "growth_factor": 2., "backoff_factor": .5,
                         "growth_interval": 2000, "_growth_tracker": 3},
    }
    path = tmp_path / "last.pt"
    save_checkpoint_atomic(checkpoint, path)
    saved = load_checkpoint(path)
    with pytest.raises(ValueError, match="CPU/CUDA"):
        validate_rng_state(saved["rng_state"], train, val, expect_cuda=False)
    with pytest.raises(ValueError, match="precision"):
        validate_precision_state(saved, amp_enabled=False)
    validate_precision_state(saved, amp_enabled=True)
    validate_rng_state(saved["rng_state"], train, val, expect_cuda=True)
    train.manual_seed(1)
    val.manual_seed(2)
    restore_rng_state(saved["rng_state"], train, val)
    assert torch.equal(restored[0], cuda_states[0])
    assert torch.equal(train.get_state(), state["loader_generator"])
    assert torch.equal(val.get_state(), state["validation_generator"])

    class Param:
        device = torch.device("cuda:0")

    calls = []
    param = Param()
    model = SimpleNamespace(load_state_dict=lambda tensors, strict: calls.append(("model", strict)))
    optimizer = SimpleNamespace(load_state_dict=lambda tensors: calls.append(("optimizer", tensors)),
                                param_groups=[{"params": [param], "fused": False, "capturable": False}],
                                state={param: {"step": torch.ones(())}})
    scaler = SimpleNamespace(load_state_dict=lambda state: calls.append(("scaler", state)))
    restore_training_state(saved, model, optimizer, scaler, cuda=True)
    assert [name for name, _ in calls] == ["model", "optimizer", "scaler"]
    optimizer.state[param]["exp_avg"] = torch.ones(1)
    with pytest.raises(ValueError, match="wrong device"):
        restore_training_state(saved, model, optimizer, scaler, cuda=True)
    for field, value in (("device", "cpu"), ("batch", 32), ("amp_fp16", False), ("strategy", "FFT"),
                         ("architecture", "densenet121"), ("split_sha256", "different")):
        effective = {"device": "cuda:0", "batch": 64, "amp_fp16": True, "strategy": "FE",
                     "architecture": "resnet50", "split_sha256": "recorded"}
        with pytest.raises(ValueError, match="hash mismatch"):
            validate_config_hash({"config_hash": compute_config_hash(effective)}, effective | {field: value})


def test_named_queues_share_run_root_with_independent_state(tmp_path, monkeypatch):
    from htl.eval.artifacts import read_json

    def resolve(requests):
        return [(name, None, {"kind": "synthetic"}, name) for name in requests]

    monkeypatch.setattr(runner, "resolve_queue", resolve)
    monkeypatch.setattr(runner, "InputVerifier", lambda _: None)
    monkeypatch.setattr(runner, "_run_one", lambda *_: "finished")
    out = tmp_path / "runs"
    assert runner.run_queue(["fe-1", "fe-2"], out, repository=tmp_path, queue_name="fe")[0]["status"] == "done"
    fe = read_json(out / "experiment_queue.fe.json")
    runner.run_queue(["pft-1", "fft-1"], out, repository=tmp_path, queue_name="pft-fft")
    assert read_json(out / "experiment_queue.fe.json") == fe
    assert [row["run_id"] for row in read_json(out / "experiment_queue.pft-fft.json")] == ["pft-1", "fft-1"]
    with pytest.raises(ValueError, match="Queue order"):
        runner.run_queue(["fe-2", "fe-1"], out, repository=tmp_path, queue_name="fe")
    with pytest.raises(ValueError, match="Queue name"):
        runner.run_queue(["fe-1"], out, repository=tmp_path, queue_name="../escape")
    with runner._exclusive(out / ".queue.lock"):
        with pytest.raises(RuntimeError, match="Another writer"):
            runner.run_queue(["pft-1"], out, repository=tmp_path, queue_name="pft-fft")


def test_cuda_probe_refuses_external_data_loader():
    from htl.data.loader import create_dataloader
    from htl.train.cuda_readiness import require_probe

    train = create_dataloader(list(range(128)), "train", num_workers=0)
    validation = create_dataloader(list(range(64)), "validation", batch_size=64, num_workers=0)
    with pytest.raises(PermissionError, match="only generated probe data"):
        require_probe(train, validation, torch.device("cuda:0"), True, "FE", 2)
