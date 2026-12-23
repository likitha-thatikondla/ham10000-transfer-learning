"""Explicit synthetic and authorized production queues on the same lifecycle."""

import gc
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from htl.data.dataset import HAM10000Dataset
from htl.data.loader import create_dataloader
from htl.eval.artifacts import read_json, read_resolved_config, write_json
from htl.eval.evaluator import evaluate_validation
from htl.models.factory import build_model
from htl.train.authorization import (
    admit_run, check_launch_paths, production_device, read_approval, runtime_preflight,
    validate_fallback_record, verify_checkout,
)
from htl.train.checkpoint import (
    compute_config_hash, load_checkpoint, validate_config_hash, validate_epoch_progress,
    validate_precision_state,
)
from htl.train.completion import REQUIRED_ARTIFACTS, finalize_run, run_status, write_metrics_csv
from htl.train.configuration import _with_batch_fallback, is_cuda_oom, oom_fallback, resolve_config, run_id
from htl.train.engine import reconcile_best_checkpoint, train_model
from htl.train.identity import determinism_identity
from htl.train.preflight import InputVerifier, RunInputs
from htl.utils.seeding import seed_everything
from htl.utils.paths import is_link


@dataclass(frozen=True)
class RunRequest:
    architecture: str
    strategy: str
    experiment: str
    inputs: RunInputs
    fixture_id: str | None = None


@contextmanager
def _exclusive(path):
    """Refuse a concurrent writer or an abandoned lock requiring inspection."""
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write("Exclusive training writer. Inspect before removing an abandoned lock.\n")
    except FileExistsError as exc:
        raise RuntimeError(f"Another writer or an abandoned lock exists: {path}") from exc
    try:
        yield
    finally:
        path.unlink()


@contextmanager
def _determinism(device):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cuda = torch.device(device).type == "cuda"
    if cuda:
        benchmark = torch.backends.cudnn.benchmark
        deterministic = torch.backends.cudnn.deterministic
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        if cuda:
            torch.backends.cudnn.benchmark = benchmark
            torch.backends.cudnn.deterministic = deterministic


def _restore_contract(effective, metadata, environment, device):
    if compute_config_hash(effective["run_config"]) != compute_config_hash(metadata):
        raise ValueError("Run checkpoint configuration or verified provenance changed.")
    aliases = {"torch": "pytorch", "Pillow": "pillow", "scikit-learn": "scikit_learn"}
    runtime = effective["runtime"]
    if (runtime["python"] != environment["versions"]["python"]
            or any(environment["versions"].get(aliases.get(key, key)) != value
                   for key, value in runtime["versions"].items())
            or effective["device"] != str(device)):
        raise ValueError("Run runtime no longer matches the committed environment.")
    if torch.device(device).type == "cuda" and (
        not effective["amp_fp16"] or not effective["channels_last"]
        or runtime["cuda_build"] != environment["versions"]["cuda"]
        or runtime["cudnn"] != environment["versions"]["cudnn"]
        or runtime["gpu"] != environment["gpu_name"]
        or runtime["cuda_devices"] != torch.cuda.device_count()
        or effective["determinism"] != determinism_identity()
    ):
        raise ValueError("Run CUDA runtime no longer matches the committed environment.")


def _train(config, run_dir, receipt, metadata, *, device, authorization, source_check):
    seed_everything(config["seed"])
    loaders = []
    data = config["preprocess"]
    loading = config["loader"]
    for split, batch in (("train", config["train"]["batch_size"]),
                         ("validation", loading["inference_batch_size"])):
        dataset = HAM10000Dataset(receipt.cache.path, receipt.index.path, receipt.split.path,
                                  split, resolution=data["resolution"], augmentation=config["augmentation"])
        loaders.append(create_dataloader(
            dataset, split, batch_size=batch, num_workers=loading["workers"],
            seed=config["seed"], pin_memory=loading["pin_memory"],
        ))
    options = {"pretrained": False}
    if authorization is not None:
        authorization.require(run_dir.name, config, device, receipt)
        if receipt.weight is None or receipt.weight.sha256 != config["weights"]["sha256"]:
            raise ValueError("Production requires the verified architecture-specific V1 file.")
        options = {"pretrained": True, "weights_path": receipt.weight.path}
    model = build_model(config["architecture"], config["strategy"], **options)
    receipt.require_current()
    source_check()
    return train_model(
        model, *loaders, config["architecture"], config["strategy"],
        receipt.weights, device=device, epochs=config["epochs"], amp=config["train"]["amp"] == "fp16",
        run_dir=run_dir, run_config=metadata, verified_inputs=receipt, authorization=authorization,
    )


class _TrainingOOM(Exception):
    """Used only for typed CUDA allocator errors from the training stage."""


def _run_one(run_dir, request, config, verifier, *, device="cpu", receipt=None, authorization=None,
             approval=None, fallback_details=None):
    def source_check():
        if approval is None:
            verifier.require_source()
        else:
            verify_checkout(approval, verifier)

    source_check()
    if receipt is None:
        receipt = verifier.verify(config, request.inputs, request.fixture_id)
    if config["kind"] == "production":
        if authorization is None or approval is None:
            raise PermissionError("Production execution requires an admitted run.")
        authorization.require(run_dir.name, config, device, receipt)
    metadata = {"kind": config["kind"], "seed": config["seed"], "fixture_id": request.fixture_id,
                "resolved": config, **receipt.identity()}
    if authorization is not None:
        metadata["approval_ref"] = authorization.authority_ref
    if fallback_details is not None:
        metadata["batch_fallback_details"] = fallback_details
    steps = sum(receipt.training_counts) // config["train"]["batch_size"]
    run_dir.mkdir(exist_ok=True)
    with _exclusive(run_dir / ".run.lock"), _determinism(device):
        if (run_dir / "DONE").exists():
            marker = read_json(run_dir / "DONE")
            digest = marker["config_hash"]
            effective = read_resolved_config(run_dir / "config.yaml", digest)
            _restore_contract(effective, metadata, verifier.environment, device)
            receipt.require_current()
            if run_status(run_dir, digest) != "done":
                raise ValueError("Run could not verify DONE.")
            return "skipped"

        last = run_dir / "last.pt"
        action = "trained"
        committed = None
        if last.exists():
            committed = load_checkpoint(last)
            effective = committed["effective_config"]
            validate_config_hash(committed, effective)
            if authorization is not None:
                validate_epoch_progress(committed, epochs=config["epochs"], steps_per_epoch=steps)
                validate_precision_state(committed, amp_enabled=True)
            _restore_contract(effective, metadata, verifier.environment, device)
            if (run_dir / "config.yaml").exists():
                read_resolved_config(run_dir / "config.yaml", committed["config_hash"])
            status = run_status(run_dir, committed["config_hash"])
            action = "finalized" if status == "training_complete" else "resumed"
        elif any((run_dir / name).exists() for name in REQUIRED_ARTIFACTS):
            raise ValueError("Found run artifacts without a valid last.pt or DONE.")

        warning_messages = []
        if action != "finalized":
            source_check()
            try:
                with warnings.catch_warnings(record=True) as observed:
                    _train(config, run_dir, receipt, metadata, device=device, authorization=authorization,
                           source_check=source_check)
            except Exception as exc:
                if authorization is not None and is_cuda_oom(exc, device):
                    raise _TrainingOOM(str(exc)) from exc
                raise
            warning_messages = [str(item.message) for item in observed]
            for item in observed:
                warnings.warn_explicit(str(item.message), item.category, item.filename, item.lineno)
            committed = load_checkpoint(last)
        digest = committed["config_hash"]
        if run_status(run_dir, digest) != "training_complete":
            raise ValueError("Training returned before completing the epoch budget.")
        if authorization is not None:
            validate_epoch_progress(committed, epochs=config["epochs"], steps_per_epoch=steps)
            validate_precision_state(committed, amp_enabled=True)
        receipt.require_current()
        source_check()
        reconcile_best_checkpoint(committed, run_dir / "best.pt")
        write_json(run_dir / "config.yaml", committed["effective_config"])
        write_metrics_csv(run_dir / "metrics.csv", committed["history"])
        environment = dict(verifier.environment)
        if action == "finalized" and (run_dir / "env.json").is_file():
            earlier = read_json(run_dir / "env.json")
            if earlier.get("config_hash") != digest:
                raise ValueError("Existing environment record differs from the committed run.")
            environment = earlier
            warning_messages = earlier["determinism_warnings"]
        write_json(run_dir / "env.json", environment | receipt.identity() | {
            "config_hash": digest, "determinism_warnings": warning_messages,
            "batch_fallback": fallback_details is not None, "bn_batch_size": config["train"]["batch_size"],
            "batch_fallback_details": fallback_details,
            "scheduled_iterations": committed["global_step"],
            "scaler_step_skips": committed["total_scaler_skips"],
            "optimizer_updates": committed["global_step"] - committed["total_scaler_skips"],
            "training_class_counts": dict(zip(config["labels"], receipt.training_counts, strict=True)),
            "original_provenance": receipt.provenance_record(),
            "production_readiness": ({key: approval[key] for key in
                                      ("approval_ref", "m1", "source_review_ref", "runtime_review_ref")}
                                     if approval is not None else None),
        })
        evaluate_validation(
            run_dir, manifest=receipt.split.path, index=receipt.index.path, cache=receipt.cache.path,
            device=device, workers=config["loader"]["workers"], n_resamples=config["bootstrap"]["resamples"],
            expected_config_hash=digest, verified_inputs=receipt,
            source_check=source_check,
        )
        receipt.require_current()
        source_check()
        finalize_run(run_dir, digest, manifest_path=receipt.split.path, source_check=source_check)
        return action


def resolve_queue(requests):
    """Validate and fingerprint an ordered queue without authorizing execution."""
    prepared = []
    for request in requests:
        config = resolve_config(request.architecture, request.strategy, request.experiment)
        if config["kind"] == "production" and request.fixture_id is not None:
            raise ValueError("A production run ID cannot carry a synthetic fixture identifier.")
        name = run_id(config, request.fixture_id)
        paths = {key: str(Path(value).resolve()) if value is not None else None for key, value in
                 vars(request.inputs).items()}
        prepared.append((name, request, config, compute_config_hash({"config": config, "paths": paths})))
    names = [item[0] for item in prepared]
    if not names or len(names) != len(set(names)):
        raise ValueError("Supply a nonempty, ordered queue with unique run IDs.")
    if len({item[2]["kind"] for item in prepared}) != 1:
        raise ValueError("Synthetic and production requests require separate queues.")
    return prepared


def _fallback_details(base, alternate, receipt):
    count = sum(receipt.training_counts)
    original, effective = (item["train"]["batch_size"] for item in (base, alternate))
    return {
        **alternate["batch_fallback"], "original_steps_per_epoch": count // original,
        "effective_steps_per_epoch": count // effective,
        "original_optimizer_update_budget": (count // original) * base["epochs"],
        "effective_optimizer_update_budget": (count // effective) * alternate["epochs"],
    }


def _archive_failed_attempt(run_dir, attempts, journal, record, batch, *, permit_fallback):
    """Preserve an attempt on the same output filesystem before allowing a restart."""
    destination = attempts / f"batch-{batch}"
    if not run_dir.is_dir() or is_link(run_dir) or destination.exists() or is_link(destination):
        raise RuntimeError("Unsafe failed-attempt archive state. Inspect before retrying.")
    write_json(journal, record | {"status": "archiving", "failed_batch": batch})
    run_dir.rename(destination)
    write_json(journal, record | {
        "status": "fallback_ready" if permit_fallback else "disposition_required",
        "failed_batch": batch, "archive": destination.name,
    })


def _production_attempts(output, request, base, readiness, name, receipt):
    approval, verifier, device = readiness.approval, readiness.verifier, readiness.device
    run_dir = output / name
    attempts = output / "failed_attempts" / name
    journal = attempts / "attempt.json"
    record = {"base_config_hash": compute_config_hash(base), "inputs": receipt.identity(),
              "approval_ref": approval["approval_ref"]}
    config, fallback = base, None
    if is_link(attempts.parent) or is_link(attempts):
        raise ValueError("Failed-attempt archives must stay inside the production output directory.")
    if attempts.exists():
        validate_fallback_record(journal, record)
        # Reconstruct the exact approved variant from the validated journal.
        config = _with_batch_fallback(base)
        fallback = _fallback_details(base, config, receipt)
    while True:
        verify_checkout(approval, verifier)
        admission = admit_run(readiness, name, base, config, receipt,
                              fallback_journal=journal if fallback is not None else None)
        try:
            return _run_one(run_dir, request, config, verifier, device=device, receipt=receipt,
                            authorization=admission, approval=approval, fallback_details=fallback)
        except _TrainingOOM as error:
            original = error.__cause__
            batch = config["train"]["batch_size"]
            committed = (run_dir / "last.pt").exists() or is_link(run_dir / "last.pt")
            allow = batch == 64 and not committed
            # Keep the error text with the preserved attempt and leave a hold
            # for committed progress or a second allocator failure.
            attempts.mkdir(parents=True, exist_ok=True)
            _archive_failed_attempt(run_dir, attempts, journal,
                                    record | {"reason": str(original), "committed_progress": committed},
                                    batch, permit_fallback=allow)
            if not allow:
                raise RuntimeError("CUDA OOM attempt preserved. Explicit disposition is required.") from original
            config = oom_fallback(config, original, device=device, committed_epochs=0)
            fallback = _fallback_details(base, config, receipt)
            # The failed stack may hold CUDA tensors. Release that reference
            # before rebuilding the model and loaders on the next iteration.
            del original
        gc.collect()
        torch.cuda.empty_cache()


def run_queue(requests, output_root, *, repository, production=None, queue_name=None):
    """Run the CPU smoke or a separately approved CUDA production queue."""
    if queue_name is not None and not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", queue_name):
        raise ValueError("Queue name must contain lowercase ASCII letters, digits and single hyphens.")
    prepared = resolve_queue(requests)
    is_production = prepared[0][2]["kind"] == "production"
    approval = None
    device = "cpu"
    receipts = {}
    if is_production:
        if production is None:
            raise PermissionError("Production training requires explicit authorization and M1 disposition.")
        approval = read_approval(production.approval, prepared)
        check_launch_paths(production, output_root, prepared)
        device = production_device(production.device)
        verifier = InputVerifier(repository)
        verify_checkout(approval, verifier)
        for name, request, config, _ in prepared:
            readiness = runtime_preflight(approval, production, verifier, device, request.inputs.cache)
            receipt = verifier.verify(config, request.inputs)
            admit_run(readiness, name, config, config, receipt)
            receipts[name] = receipt
    elif production is not None:
        raise PermissionError("The synthetic CPU queue cannot use a production session.")
    else:
        verifier = InputVerifier(repository)
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    queue_file = "experiment_queue.json" if queue_name is None else f"experiment_queue.{queue_name}.json"
    queue_path = output / queue_file
    if is_link(queue_path):
        raise ValueError("Queue state must remain in the queue output directory.")
    with _exclusive(output / ".queue.lock"):
        records = [{"run_id": name, "request_hash": digest, "status": "pending"}
                   for name, _, _, digest in prepared]
        if queue_path.exists():
            old = read_json(queue_path)
            if (not isinstance(old, list) or
                    [(row["run_id"], row["request_hash"]) for row in old] !=
                    [(row["run_id"], row["request_hash"]) for row in records] or
                    any(row["status"] not in ("pending", "running", "done", "failed") for row in old)):
                raise ValueError("Queue order, run identity or status differs from the recorded queue.")
            records = old

        for record, (name, request, config, _) in zip(records, prepared, strict=True):
            if is_link(output / name):
                raise ValueError("Run paths must remain in the queue output directory.")
            record.update(status="running", reason=None, action=None)
            write_json(queue_path, records)
            try:
                if approval is None:
                    action = _run_one(output / name, request, config, verifier)
                else:
                    readiness = runtime_preflight(approval, production, verifier, device, request.inputs.cache)
                    action = _production_attempts(output, request, config, readiness, name, receipts[name])
            except Exception as exc:
                record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                write_json(queue_path, records)
                raise
            record.update(status="done", action=action)
            write_json(queue_path, records)
    return records
