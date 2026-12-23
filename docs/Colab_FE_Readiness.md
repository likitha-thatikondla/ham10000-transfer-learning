# Colab FE readiness and launch

Before reserving a GPU, record the reviewed source and acquisition terms and the owner's conditional M1 decision covering the bounded readiness session. Use a fresh single-GPU Colab runtime. The setup, dataset checks, and generated-input probes below are preparation. Cell 8 starts the real FE queue and requires the owner's separate approval file. Keep the Drive project private. The only real image batches read here before launch are training batches for the loader benchmark. The existing runner handles training and validation after launch.

## 1. Mount Drive and pin the checkout

Replace the commit text with the full hash printed after pushing the reviewed commit. If the repository requires authentication, use your existing Colab Git authentication without embedding credentials in the URL or notebook.

```python
from google.colab import drive
from pathlib import Path
from datetime import datetime, timezone
import json, os, re, subprocess, sys, uuid

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/ham10000-tl")
REPO = Path("/content/ham10000-tl-src")
LOCAL = Path("/content/ham10000-tl-staged")
REMOTE = "https://github.com/likitha-thatikondla/ham10000-transfer-learning.git"
COMMIT = "PASTE_REVIEWED_40_CHARACTER_COMMIT"
assert re.fullmatch(r"[0-9a-f]{40}", COMMIT)
assert DRIVE.is_dir()
if not (REPO / ".git").is_dir():
    subprocess.run(["git", "clone", "--no-checkout", REMOTE, str(REPO)], check=True)
def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True).strip()
assert git("remote", "get-url", "origin") == REMOTE
git("fetch", "origin", COMMIT)
git("checkout", "--detach", COMMIT)
assert git("rev-parse", "HEAD") == COMMIT
assert not git("status", "--porcelain")
os.chdir(REPO)
os.environ["PYTHONPATH"] = str(REPO / "src")
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(REPO / "src"))
LOCAL.mkdir(exist_ok=True)
EVIDENCE = DRIVE / "reports" / "readiness" / (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
)
EVIDENCE.mkdir(parents=True, exist_ok=False)
LOCK = REPO / "requirements-colab.lock"
MARGIN = 3_000_000_000
DEVICE = "cuda:0"
print(EVIDENCE)
```

## 2. Verify the runtime and storage

Run on the pinned Colab package baseline. The checked-in lock records the previous Colab environment. The production preflight compares its core package pins and the separate production record pins Python, CUDA, cuDNN and GPU. If there is a mismatch, stop and restore the matching runtime or obtain a separately reviewed lock. Installing unrelated packages from the full Colab snapshot can consume GPU time and destabilize the environment.

```python
import importlib.metadata
import torch
from htl.train.authorization import production_device
from htl.train.preflight import FROZEN, InputVerifier, RunInputs, check_session
from htl.eval.artifacts import read_json, write_json
from htl.utils.hashing import sha256_file

device = production_device(DEVICE)
assert torch.cuda.device_count() == 1
verifier = InputVerifier(REPO)
assert verifier.source["git_commit"] == COMMIT and verifier.source["git_dirty"] is False
drive_cache = DRIVE / "cache/cache_224.npy"
drive_index = DRIVE / "cache/cache_224_index.csv"
local_cache = LOCAL / drive_cache.name
local_index = LOCAL / drive_index.name
cache_bytes = drive_cache.stat().st_size
assert cache_bytes == 1_507_538_048
storage = check_session(verifier.environment, device=device, lock_path=LOCK, drive_dir=DRIVE,
                        local_dir=LOCAL, cache_bytes=cache_bytes, local_margin_bytes=MARGIN,
                        staged_cache_bytes=local_cache.stat().st_size if local_cache.exists()
                        and local_cache.stat().st_size == cache_bytes else 0)
assert importlib.metadata.version("psutil") == next(
    line.split("==", 1)[1] for line in LOCK.read_text().splitlines() if line.startswith("psutil==")
)
assert verifier.environment["host_ram_available_bytes"] > 0
free, total = torch.cuda.mem_get_info(device)
assert 0 < free <= total
write_json(EVIDENCE / "environment.json", {"capture": verifier.environment,
           "storage": storage, "gpu_free_bytes": free, "gpu_total_bytes": total})
print(verifier.environment["versions"], storage)
```

## 3. Stage and hash the cache and index

Transfer timing measures the Drive stream and simultaneous SHA-256. Local SHA-256 is reread independently after the copy. A reuse result has no transfer time.

```python
import hashlib
from time import perf_counter

def stage(source, target, expected):
    if target.is_file() and sha256_file(target) == expected:
        assert sha256_file(source) == expected
        return {"bytes": target.stat().st_size, "reused": True, "copy_seconds": None, "sha256": expected}
    temporary = target.with_suffix(target.suffix + ".partial")
    digest = hashlib.sha256()
    start = perf_counter()
    with source.open("rb") as src, temporary.open("wb") as dst:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            digest.update(block)
            dst.write(block)
    seconds = perf_counter() - start
    assert digest.hexdigest() == expected, source
    assert sha256_file(temporary) == expected, temporary
    temporary.replace(target)
    return {"bytes": target.stat().st_size, "reused": False, "copy_seconds": seconds, "sha256": expected}

transfer = {"cache": stage(drive_cache, local_cache, FROZEN["cache"]),
            "index": stage(drive_index, local_index, FROZEN["index"])}
write_json(EVIDENCE / "transfer.json", transfer)
print(transfer)
```

## 4. Verify provenance and stage V1 weights

Place the three approved V1 files in Drive `weights_cache/`. If missing, copy the exact local files listed in the readiness record before using the GPU. The verified local archive is 5.58 GB. Leave `HASH_DRIVE_ARCHIVE` false to use the local byte-verification evidence and avoid a second large Drive read, or set it true if the owner requires byte verification of the Drive copy. Independent of that option, the active original metadata and frozen provenance manifest must match.

```python
from htl.train.checkpoint import compute_config_hash
from htl.train.configuration import resolve_config
from htl.train.runner import RunRequest, resolve_queue

ARCHITECTURES = ("resnet50", "densenet121", "efficientnet_b0")
HASH_DRIVE_ARCHIVE = False
data_manifest = DRIVE / "manifests/data_manifest.json"
split = DRIVE / "manifests/split_manifest.csv"
metadata = DRIVE / "raw/HAM10000_metadata.csv"
archive = DRIVE / "raw/archive (3).zip"
assert sha256_file(data_manifest) == "708559d98eb1940682c71b2f867a45c2ae4bfa64d18a377b9e7be93bbbbc0974"
assert archive.stat().st_size == 5_582_914_511
weights = {}
inputs = {}
receipts = {}
for architecture in ARCHITECTURES:
    config = resolve_config(architecture, "FE", "e0")
    identity = config["weights"]
    weight = LOCAL / identity["filename"]
    stage(DRIVE / "weights_cache" / weight.name, weight, identity["sha256"])
    weights[architecture] = weight
    inputs[architecture] = RunInputs(data_manifest, split, local_cache, local_index, weight,
                                     archive if HASH_DRIVE_ARCHIVE else None, metadata)
    receipts[architecture] = verifier.verify(config, inputs[architecture])
write_json(EVIDENCE / "provenance.json", {arch: {"sha256": receipt.identity(),
           "raw": receipt.provenance_record(), "train_counts": receipt.training_counts}
           for arch, receipt in receipts.items()})
eda = DRIVE / "reports/eda"
eda_products = ("overall_class_distribution.csv", "class_distribution.csv",
                "class_distribution_by_split.csv", "class_distribution.png",
                "missing_values.csv", "missing_values_by_split.csv", "age_overall.csv",
                "age_by_class.csv", "age_distribution.png", "sex_overall.csv", "sex_by_class.csv",
                "localization_overall.csv", "localization_by_class.csv", "eda_summary.md")
missing_eda = [name for name in eda_products if not (eda / name).is_file() or not (eda / name).stat().st_size]
train_grids = sorted(p.name for p in (eda / "train_samples").glob("*.png") if p.stat().st_size)
print({"missing_eda": missing_eda, "train_grids": train_grids})
write_json(EVIDENCE / "eda_inventory.json", {"missing": missing_eda, "train_grids": train_grids})
assert not missing_eda and len(train_grids) == 7
```

## 5. Measure loader and CUDA FFT throughput

Run the existing train transform and pinned cache with two persistent workers and batch 64. Time 50 training batches after three warm-ups. Each synthetic FFT probe times 20 AMP training steps after three warm-ups at batch 64 on the same GPU. The engine step window includes host-to-device copy, normalization, forward/backward, optimizer, gradient clipping and scaler, with synchronization. Record the results alongside the historical T4 measurements and note that these step windows include more work than the historical microbenchmark. A slower denominator alone does not close the recorded M1 failure.

```python
from htl.data.dataset import HAM10000Dataset
from htl.data.loader import create_dataloader

def loader_benchmark():
    config = resolve_config(ARCHITECTURES[0], "FE", "e0")
    train = HAM10000Dataset(local_cache, local_index, split, "train", resolution=224,
                           augmentation=config["augmentation"])
    loader = create_dataloader(train, "train", batch_size=64, num_workers=2, seed=42, pin_memory=True)
    assert loader.persistent_workers and loader.drop_last
    batches = iter(loader)
    for _ in range(3):
        next(batches)
    start = perf_counter()
    for _ in range(50):
        images, labels = next(batches)
        assert images.shape == (64, 3, 224, 224) and labels.shape == (64,)
        assert images.dtype == torch.uint8 and images.is_pinned()
    seconds = perf_counter() - start
    return {"images_per_second": 3200 / seconds, "seconds": seconds, "timed_batches": 50}

def probe(code, *args):
    subprocess.run([sys.executable, "-c", code, *(str(arg) for arg in args)], cwd=REPO, check=True)

loader_result = loader_benchmark()
fft_results = {}
# The short FFT checkpoints are scratch data. The AMP resume checks below write to Drive.
for architecture in ARCHITECTURES:
    scratch = LOCAL / "fft-probes" / EVIDENCE.name / architecture
    target = EVIDENCE / f"fft-{architecture}.json"
    probe("""
import sys
from pathlib import Path
from htl.eval.artifacts import write_json
from htl.train.cuda_readiness import benchmark
arch, weight, output, record = sys.argv[1:]
write_json(Path(record), benchmark(arch, Path(weight), Path(output)))
""", architecture, weights[architecture], scratch, target)
    fft_results[architecture] = read_json(target)
measured_threshold = 1.2 * max(row["images_per_second"] for row in fft_results.values())
speed = {"historical_loader": 271.30, "historical_threshold": 511.08,
         "same_session_threshold": measured_threshold, "loader": loader_result, "fft": fft_results,
         "loader_meets_historical_threshold": loader_result["images_per_second"] >= 511.08,
         "loader_meets_same_session_threshold": loader_result["images_per_second"] >= measured_threshold,
         "peak_allocated_gpu_under_14_gb": all(row["peak_gpu_memory_bytes"] <= 14_000_000_000
                                             for row in fft_results.values()),
         "fft_process_ram_under_10_gb": all(row["process_peak_rss_bytes"] <= 10_000_000_000
                                           for row in fft_results.values())}
write_json(EVIDENCE / "throughput.json", speed)
print(speed | {"fft": {arch: row["images_per_second"] for arch, row in fft_results.items()}})
assert speed["peak_allocated_gpu_under_14_gb"] and speed["fft_process_ram_under_10_gb"]
```

Process high-water RAM is measured for each FFT probe. Track full production host RAM separately when the real workers and validation are active. Record an M1 blocker if the numeric gate is still unmet.

## 6. Verify AMP, resume, and Drive persistence

The first process verifies FE backbone and BatchNorm buffer invariance for all three architectures on generated images. EfficientNet-B0 also runs a two-epoch control. Its second run deliberately stops immediately after the first atomic `last.pt` write on Drive. A new process reloads, repairs the selected checkpoint as necessary, and resumes. Review the scaler state and metric deltas. The same cell checks recovery after a typed CUDA allocator OOM and exercises the C6 eligibility rules. The forced allocation exceeds physical VRAM and launches no kernels. The production queue fallback lifecycle has separate targeted fixture coverage. The smoke does not satisfy the separate real-data T-09.3 requirement.

```python
probe("""
import sys
from pathlib import Path
from htl.eval.artifacts import write_json
from htl.train.cuda_readiness import check_frozen_backbone, start_resume_probe
evidence, local, resnet, dense, efficient = map(Path, sys.argv[1:])
for arch, weight in (("resnet50", resnet), ("densenet121", dense)):
    result = check_frozen_backbone(arch, weight, local / arch)
    write_json(evidence / f"amp-{arch}.json", result)
start_resume_probe(efficient, evidence / "drive-resume")
""", EVIDENCE, LOCAL / "fe-probes" / EVIDENCE.name, *(weights[a] for a in ARCHITECTURES))

probe("""
import sys
from pathlib import Path
from htl.eval.artifacts import write_json
from htl.train.cuda_readiness import finish_resume_probe
evidence, weight = map(Path, sys.argv[1:])
write_json(evidence / "drive-resume.json", finish_resume_probe(weight, evidence / "drive-resume"))

from htl.train.authorization import production_device
from htl.train.configuration import oom_fallback, resolve_config
import torch

device = production_device("cuda:0")
config = resolve_config("efficientnet_b0", "FE", "e0")
capacity = torch.cuda.get_device_properties(device).total_memory
try:
    torch.empty(capacity + 1, dtype=torch.uint8, device=device)
except torch.cuda.OutOfMemoryError as error:
    fallback = oom_fallback(config, error, device=device, committed_epochs=0)
    assert fallback["train"]["batch_size"] == 32
    try:
        oom_fallback(config, error, device=device, committed_epochs=1)
    except ValueError as hold:
        assert "Preserve the run" in str(hold)
    else:
        raise AssertionError("Expected the post-commit fallback to stop.")
else:
    raise AssertionError("Expected a typed allocator OOM beyond physical memory.")
torch.cuda.empty_cache()
small = torch.ones(64, device=device)
assert small.sum().item() == 64
write_json(evidence / "allocator-oom.json", {"typed_allocator_oom": True, "allocator_recovered": True,
           "effective_batch_per_c6": 32, "refused_after_committed_epoch": True,
           "scope": "allocator and C6 policy probe"})
""", EVIDENCE, weights["efficientnet_b0"])
print(read_json(EVIDENCE / "drive-resume.json"))
```

## 7. Prepare the evidence and pause for the owner

Create ordered request files and a pin record with facts observed in this session. The owner must review the evidence and supply the external fields in an independently authored `fe-approval.json`. The approval uses the exact schema in [Checkpoint and Metrics](Checkpoint_and_Metrics.md). Copy the factual pin fields from `fe-pins-for-review.json` and add:

- `approval_ref` for the explicit authorization of the three listed FE run IDs.
- `source_review_ref` and `runtime_review_ref` for the signed-off source snapshot and this session's runtime/probe evidence.
- `m1` with `status` of `accepted` or `formal_disposition` and the owner's nonempty `reference`. If any M1 criterion is outstanding, use an explicit disposition if the owner approves one.
- Cite the owner's written decision about the real-data CUDA checks and when they must be completed. The generated-input probe is readiness evidence. T-09.3, the real overfit tests and the duplicate experiment belong to the later M2 gate in the implementation plan. Follow any stricter pre-FE requirement in the owner's decision.

```python
def request_rows(strategies):
    return [RunRequest(arch, strategy, "e0", inputs[arch])
            for strategy in strategies for arch in ARCHITECTURES]

def serialize(requests):
    return [vars(request) | {"inputs": {key: str(value) if value is not None else None
                                       for key, value in vars(request.inputs).items()}}
            for request in requests]

fe_requests = request_rows(("FE",))
later_requests = request_rows(("PFT", "FFT"))
fe_ids = [row[0] for row in resolve_queue(fe_requests)]
later_ids = [row[0] for row in resolve_queue(later_requests)]
assert len(fe_ids) == 3 and len(later_ids) == 6 and not set(fe_ids).intersection(later_ids)
write_json(EVIDENCE / "fe-requests.json", serialize(fe_requests))
write_json(EVIDENCE / "pft-fft-requests.json", serialize(later_requests))
tree = verifier.require_source()
env = verifier.environment
facts = {"version": 1, "checkout_commit": COMMIT,
         "source_tree_sha256": tree["hash"], "source_tree": tree,
         "runtime": {"lock_sha256": storage["lock_sha256"], "python": env["versions"]["python"],
                     "cuda": env["versions"]["cuda"], "cudnn": env["versions"]["cudnn"],
                     "gpu_name": env["gpu_name"]},
         "runs": {name: receipts[request.architecture].identity() | {"config_hash": compute_config_hash(config)}
                  for name, request, config, _ in resolve_queue(fe_requests)}}
write_json(EVIDENCE / "fe-pins-for-review.json", facts)
print("Send these three IDs and the evidence location for owner review:", fe_ids, EVIDENCE)
```

## 8. Launch the approved three-run queue

Run this cell manually only after the owner supplies approval. The runner preflights all three requests before training. Drive `runs/` holds the canonical run directories and the named FE state. The later six runs require their own approval and use `--queue-name pft-fft` in the same `runs/` directory.

```python
APPROVAL = EVIDENCE / "fe-approval.json"
REQUESTS = EVIDENCE / "fe-requests.json"
RUNS = DRIVE / "runs"
assert APPROVAL.is_file(), "Waiting for the owner's external FE approval."
approval = read_json(APPROVAL)
assert set(approval["runs"]) == set(fe_ids)
assert all(approval[key] == value for key, value in facts.items())
command = [sys.executable, "-u", str(REPO / "scripts/train_queue.py"), str(REQUESTS),
           "--output", str(RUNS), "--queue-name", "fe", "--approval", str(APPROVAL),
           "--lock", str(LOCK), "--drive", str(DRIVE), "--local", str(LOCAL),
           "--local-margin-bytes", str(MARGIN), "--device", DEVICE]
with (EVIDENCE / "fe-queue.log").open("a", encoding="utf-8") as log:
    process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
import psutil
from threading import Thread
from time import sleep

def sample_queue_ram(proc, destination):
    root = psutil.Process(proc.pid)
    with destination.open("a", encoding="utf-8") as stream:
        while proc.poll() is None:
            try:
                workers = root.children(recursive=True)
            except psutil.NoSuchProcess:
                break
            included = 0
            pss = 0
            for child in [root, *workers]:
                try:
                    pss += child.memory_full_info().pss
                    included += 1
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            memory = psutil.virtual_memory()
            row = {"utc": datetime.now(timezone.utc).isoformat(), "queue_pid": proc.pid,
                   "processes_included": included, "processes_seen": len(workers) + 1,
                   "queue_and_worker_pss_bytes": pss,
                   "host_used_bytes": memory.total - memory.available}
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            sleep(15)

Thread(target=sample_queue_ram, args=(process, EVIDENCE / "fe-host-ram.jsonl"), daemon=True).start()
print("Queue PID:", process.pid)
```

## 9. Monitor and resume

Use the 15-second host RAM samples to review the peak observed for the queue and its workers. Check the count of processes included in each sample and the system RAM reading. Checkpoint modification times and queue state expose durable progress during the run. Use each completed run's metrics CSV for the per-epoch times and scaler skips.

```python
def status():
    state = RUNS / "experiment_queue.fe.json"
    if state.is_file():
        for row in read_json(state):
            run = RUNS / row["run_id"]
            print(row["run_id"], row["status"], row.get("action"), row.get("reason"))
            for p in (run / "last.pt", run / "DONE"):
                if p.exists():
                    print("  ", p.name, datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat())
    log = EVIDENCE / "fe-queue.log"
    if log.exists():
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]))
    if "process" in globals():
        print("Queue exit code:", process.poll())

status()
```

If Colab disconnects, first establish whether the queue process is alive. An active process can continue writing after a browser disconnect. Let it finish or stop it cleanly before restarting the queue. If the runtime was replaced, rerun checkout, environment, staging and identity verification at the same commit and local paths. Reopen the **original** evidence directory and reuse the original approved request file and approval, with a fresh preflight and renewed review if the pinned runtime or source changed. After cells 1–7 capture the new session, set `EVIDENCE = Path("/content/drive/MyDrive/ham10000-tl/reports/readiness/<original-session>")` and rerun cell 8, which checks the new factual pins against the original approval. Use the original three IDs and `fe` queue name. The runner skips valid `DONE` runs and resumes committed epochs from `last.pt`. An abandoned `.queue.lock` requires manual inspection. Clear it only after confirming that all old writers are gone and reviewing the last durable artifacts. Keep the queue journal, run outputs, and checkpoints. Handle a failure or batch-size fallback through the runner's existing policy and retain its journal.
