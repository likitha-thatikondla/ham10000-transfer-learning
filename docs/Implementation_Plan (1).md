# Implementation Plan
## Transfer Learning for Medical Image Classification Using HAM10000

| Field | Value |
|---|---|
| Version | 1.0 (draft for approval) |
| Date | 2026-12-08 |
| Authority | `PRD.md`, `TRD.md`, `Technical_Stack_and_Experiment_Design.md` (hereafter **TSED**) are the source of truth. This plan sequences and operationalises them; it changes no decision. |
| Companion | `Test_Plan.md` (test IDs `T-nn` referenced here are defined there; `T-01…T-15` originate in TRD §19) |
| Contains | Workflow, tasks, schemas, sequencing, and completion criteria. **No implementation code.** |

### Conventions
- **Phases P0–P6** are the PRD §16 phases. **Tasks** are `P<phase>.<n>`. **Milestones** `M0–M6` are the phase exit gates.
- **Where** column: **L** = laptop (CPU, 16 GB), **C** = Colab T4. **Assist** column: **H** = hand-written/own review essential, **X** = Codex-suitable boilerplate (then reviewed), per TSED §1.5.
- Effort and GPU-time figures are **[E]** (estimates) until the Phase-1 benchmark replaces them. Evidence tags: **[F]** recalled fact (unverified this session), **[E]** estimate, **[D]** decision, **[L]** literature.
- Identifiers `D*`, `U*`, `A*`, `C*`, `E*`, `P1–P10` (comparisons) are those of the TRD/TSED. Phase tasks are written `P#.#`; comparisons are written `Cmp-P1…P10` here to avoid collision.

---

## 1. Planning Basis

### 1.1 What is fixed
All parameters in TSED §4.1 (Master Configuration Reference), the experiment matrix E0–E10 and tiers (TRD §12), the freeze maps (TRD §9.4), the evaluation and test-access protocol (TRD §13, TSED §3), and decisions D1–D35. This plan never restates them; it points to them.

### 1.2 Unresolved dependencies (explicit register)

The previous deliverable ended with questions that have **not been answered**. They are carried here as unresolved dependencies, each with the **default this plan applies if no decision arrives**, so work is never blocked. A default is a scheduling convenience, not a decision: it is logged in the freeze file and can be reversed before the freeze.

| ID | Unresolved item | Blocks | Needed by | Default if undecided | Cost of default being wrong |
|---|---|---|---|---|---|
| **A1** | Seed-variance pilot (4 EfficientNet-B0 runs) to calibrate sweep tie margin | P4.1 sweeps | Start of P4 | **Not executed**; TRD tie margin 0.005 applies | Sweep tie-breaks may be noise-driven; mitigated by reporting val curves |
| **A2** | Melanoma precision companion in success table | P5 report | Before freeze (U6 window) | Melanoma precision is **reported anyway**; no new threshold is added | None for reporting; success criterion lacks a precision floor |
| **A3** | NFR-03 exemption for E3 (25–40 min) | P2.12 | Start of P2 | E3 runs at 60 epochs; the overrun is **logged as a documented deviation** (the run is resumable) | Minor; preserves like-for-like convergence budget |
| **U1** | Deadline / Colab hours available | Tier sizing | End of P1 | Execute tiers in order; stop when time ends; freeze after the last completed tier | Tier 2 may never run |
| **U2** | CPU vs GPU augmentation | P1.9 → all training | End of P1 | CPU loader unless benchmark gate fails | Rework of the data module if gate fails |
| **U3** | Checkpoint-selection metric | P3 review, P4 | Before freeze | Val macro-F1, val CE tie-break | Noisy checkpoints |
| **U4** | Variance protocol (seeds vs 7-fold CV) | E6 scope | After Tier 1 | Seeds only | Split variance unmeasured (disclosed) |
| **U5** | ConvNeXt-Tiny inclusion | P4.8 | After Tier 1 | Excluded | None |
| **U6** | One-time threshold recalibration | Freeze | Before freeze | No recalibration | Thresholds stay provisional |
| **U7** | High-res value | E7 | Tier 2 | 288×288 | None |
| **U8** | Dataset access path (Dataverse / Kaggle / manual) | P0.5 | Start of P0 | Official source; manual Drive upload if blocked | Delay |
| **U9** | Class-weight exponent | E4 outcome | Before freeze | 0.5; rerun matrix only if E4 shows ≥ 0.02 val macro-F1 gain | ≈1.5–2.5 h GPU if rerun |
| **U10** | ResNet50 V1 vs V2 | E9 | Tier 2 | V1 | None |
| **U11** | ResNet50 PFT boundary | P3 interpretation | After P3 | Keep `layer4` | H2 weakly testable for ResNet50 |
| **IU-1** | GitHub access from Colab if the repo is private | P0.3 | Start of P0 | Public repo, or a read-only token stored in Colab secrets, or a zipped release on Drive | Delay |
| **IU-2** | A *measurable* rule for the one-time epoch-budget adjustment (TRD §10 allows it but gives no rule) | P3.8 | End of P3 | Rule proposed in P3.8 [E] | Budget decision becomes subjective |
| **IU-3** | Where the cache is built (laptop needs the raw archives locally) | P1.5 | P1 | Laptop; Colab if the laptop lacks disk space | Extra transfer time |

### 1.3 Two execution paths (resolves U1 operationally)

| Path | Scope | Result | When to choose |
|---|---|---|---|
| **Fast path** | P0–P3, then freeze → P5 → P6 with Tier-0 runs at default LRs (E0 + E3) | Complete valid study; no sweeps, ablations, leaky demo | Compute or time is short |
| **Full path** | Adds Tier 1, then Tier 2 as budget allows | Full evidence set | Default |

**Fast-path rule:** the freeze may occur at the end of P3 provided M3 criteria are met; sections marked *Tier 1/2* are skipped and the report lists them as not executed. This keeps a defensible deliverable at every tier (PRD §5.1).

---

## 2. Phase Overview

| Phase | Purpose | Key outputs | Exit gate | Effort **[E]** (attended) | GPU time **[E]** |
|---|---|---|---|---|---|
| P0 Setup and verification | Repo, environments, data access, Appendix-A checks | Repo, lock files, raw data, checklist status | M0 | 4–6 h | < 0.5 h |
| P1 Data pipeline | Validation, split, cache, loaders, benchmarks | Manifests, cache, benchmark record, U2/U8 resolved | M1 | 10–14 h | ≈ 0.5 h |
| P2 Baselines and pipeline | Model factory, engine, metrics, FE runs, E3, sanity | FE ×3, E3, majority baseline, validated pipeline | M2 | 12–16 h | ≈ 0.7–1.2 h |
| P3 Fine-tuning | PFT ×3, FFT ×3 at defaults | Tier-0 matrix on val, budgets frozen | M3 | 4–6 h | ≈ 1–1.5 h |
| P4 Tuning and ablations | Sweeps, E4/E5, (Tier 2), selection, freeze | Selected configs, freeze file | M4 | 6–10 h | Tier 1 ≈ 4–6 h; Tier 2 ≈ 6–8 h |
| P5 Final evaluation | One-shot test pass, statistics | R2–R6 tables | M5 | 4–6 h | < 0.5 h (inference) |
| P6 Analysis and reporting | Grad-CAM, embeddings, errors, report, doc review | Final report, release | M6 | 12–16 h | < 1 h |

Totals are consistent with TRD §18: Tier 0 ≈ 1.5–2.5 h, Tier 1 ≈ +4–6 h, Tier 2 ≈ +6–8 h of GPU time. Calendar duration is **not** specified because the schedule (U1) is unknown.

---

## 3. Cross-Cutting Implementation Specifications

### 3.1 Module build order (dependency order)

Build and test in this order; each step is useful only if the previous step's tests pass.

1. `utils`: constants (label order, class names), seeding, hashing, env capture.
2. `data`: metadata loader → integrity validator → splitter → cache builder → datasets/transforms.
3. `models`: factory, heads, freeze maps, BN policy, parameter groups.
4. `train`: engine, scheduler, checkpointing, logging, resume, retention.
5. `eval`: metrics, bootstrap, comparisons, efficiency, protocol gate.
6. `analysis`: Grad-CAM, embeddings, error analysis, plotting.

### 3.2 Persistence layout (Drive)

```
MyDrive/ham10000-tl/
├── raw/            # archives + metadata CSV (or checksums only if quota requires)
├── cache/          # cache_224.npy, cache_224_index.csv, checksums (and 288 variant, Tier 2)
├── manifests/      # data_manifest.json, split_manifest.csv, split_leaky_demo.csv
├── weights_cache/  # torchvision weight files (D35)
├── runs/           # one directory per run
└── reports/        # tables, figures (PNG), freeze file, test access log
```

### 3.3 Artifact schemas

| Artifact | Required fields |
|---|---|
| `data_manifest.json` | Per file: name, SHA-256, bytes, source URL/DOI, retrieval date, licence; dataset counts |
| `split_manifest.csv` | `image_id, lesion_id, group_id, dx, label, fold, split` (`group_id` equals `lesion_id` unless duplicate groups were merged). Metadata for analysis is joined from the original CSV by `image_id` |
| Cache index | `row, image_id, orig_width, orig_height` |
| Run directory | `config.yaml` (fully resolved), `env.json`, `metrics.csv`, `last.pt` (until completion), `best.pt`, `val_logits.npz`, `DONE`, later `test_logits.npz` |
| `metrics.csv` columns | `epoch, train_loss_w, train_loss_unw, val_loss_w, val_loss_unw, val_macro_f1, val_bal_acc, lr_head, lr_backbone, epoch_time_s, peak_mem_mb, is_best` |
| Logits `.npz` | `image_id, lesion_id, y_true, logits` (float32, N×7), plus `best_epoch` |
| `env.json` | Versions (Python, PyTorch, torchvision, CUDA, cuDNN, scikit-learn, NumPy, pandas, Pillow), `pip freeze`, GPU name, host RAM, vCPU count, git commit + dirty flag, config hash, split hash, cache hash, weight-file hash, determinism warnings, batch fallback flag |
| `protocol_freeze.json` | Date, commit, split/cache hashes, per-run config hashes, **run list** (C1), final thresholds, comparison list Cmp-P1…P10, status of A1–A3 and U1–U11 values at freeze |
| `test_access_log.jsonl` | Timestamp, run ids, freeze hash, commit, invocation kind (`first` / `repeat`) |
| Queue file | Ordered list of run configs with status `pending / running / done / failed` |

### 3.3.1 Definition of Done for any training run
A run counts as done only if: `DONE` marker exists; `metrics.csv` has one row per epoch of the budget; `best.pt` and `val_logits.npz` exist; `env.json` complete; config hash recorded; no NaN/Inf in logs or logits (T-23); `last.pt` removed (D31).

### 3.4 Colab driver notebook (thin; logic stays in the package)

Cell sequence: (1) mount Drive, verify GPU name, record it; (2) clone/pull the pinned commit; (3) install only missing extras; (4) copy cache from Drive to local disk, verify SHA-256; (5) capture environment; (6) load queue; (7) run queue (skip `done`, resume `running`); (8) print run summary, sync outputs. Keep each queue to a length where a disconnect costs ≤ 1 run plus ≤ 1 epoch (TSED §1.4).

### 3.5 Repository workflow
Single `main` branch with short-lived feature branches; one commit tag per phase exit (`m0-done` … `m6-done`); the freeze records the commit and **no code change** touching `data/`, `models/`, `train/`, `eval/` is allowed between freeze and the test pass (any such change requires a change-log entry and a rerun of the affected tests). Documentation changes are exempt.

### 3.6 Codex usage across phases
Delegate boilerplate and test drafting (TSED §1.5). The correctness-critical pieces are hand-written and reviewed: splitter, freeze map and BN policy, class weights, metrics, bootstrap, protocol gate. Marked **H** below.

---

## 4. Phase Specifications

## Phase 0: Setup and Verification (→ M0)

**Objective:** a reproducible workspace and verified assumptions before any pipeline work.

| Task | Description | Where | Assist | Depends on | Output |
|---|---|---|---|---|---|
| P0.1 | Create repo with TRD §16 structure; add docs; pin tooling config | L | X | none | Repo skeleton |
| P0.2 | Create laptop venv with CPU PyTorch matching Colab's major.minor (after P0.4) | L | H | P0.4 | `requirements-*.txt` |
| P0.3 | Resolve repo access from Colab (IU-1) | L/C | H | P0.1 | Working clone in Colab |
| P0.4 | First Colab session: record GPU, VRAM, RAM, vCPUs, Python/PyTorch/torchvision/CUDA/cuDNN versions → `requirements-colab.lock` | C | H | none | Lock file + environment record |
| P0.5 | Resolve **U8**; download archives and metadata; record `data_manifest.json` (hashes, URL/DOI, licence, date) | L or C | H | P0.1 | Raw data on Drive |
| P0.6 | Create Drive layout (§3.2); set weight cache path (D35) | C | H | P0.4 | Folders |
| P0.7 | Download the four architectures' ImageNet weights once; record SHA-256 | C | H | P0.6 | `weights_cache/` |
| P0.8 | Work through TRD Appendix A items #3, #4, #6, #7, #9, #12, #13 and log each as confirmed / amended | L/C | H | P0.4–P0.7 | Checklist status (amend TRD if any [F] differs) |
| P0.9 | Draft Colab driver notebook skeleton (cells in §3.4) | L | X | P0.3 | Notebook |

**Completion criteria (M0):** lock files committed; GPU/RAM/vCPU facts recorded; dataset downloaded with hashes recorded; weights cached with hashes; Appendix-A items #3, #4, #6, #7, #9, #12, #13 each have a recorded outcome; any [F] that differed has a change-log entry; U8 resolved.

**Contingencies:** dataset download blocked → manual upload; non-T4 GPU assigned → record and continue (timings flagged non-comparable); Colab Python differs from laptop → rebuild the laptop venv to match.

---

## Phase 1: Data Pipeline (→ M1)

**Objective:** a verified, leakage-safe, cached dataset and a measured input pipeline; resolve U2.

| Task | Description | Where | Assist | Depends on | Tests |
|---|---|---|---|---|---|
| P1.1 | `utils` constants (label order akiec…vasc), hashing, seeding, env capture | L | X→review | P0.1 | T-03 |
| P1.2 | Metadata loader and **integrity validator** (TRD §4.4 checks 1–6) | L | H | P1.1, P0.5 | T-01 |
| P1.3 | **Splitter**: grouped stratified 7-fold, K=7, shuffled, seed 42; fold 0 test, 1 val, 2–6 train; acceptance band 11.8–16.8% per class; fallback seeds 43, 44… in order, every attempt logged; write `split_manifest.csv` + SHA-256 | L | H | P1.2 | T-02 |
| P1.4 | Leaky-demo split (image-level stratified random, seed 42) stored separately (FR-06) | L | H | P1.2 | T-02 |
| P1.5 | **Cache builder** (resolve IU-3): iterate manifest order; RGB; 224×224 Lanczos; uint8; preallocated array; index CSV; SHA-256; verify by rebuilding once and comparing hashes | L (or C) | H | P1.3 | T-04, T-16-class cache tests in Test Plan §3.3 |
| P1.6 | Leakage audit: image-hash cross-split check; near-duplicate (perceptual-hash) report (T-19) | L | H | P1.5 | T-19 |
| P1.7 | Datasets and transforms: train augmentation (TRD §7), eval identity, GPU-side normalization, seeded worker init | L | X→review | P1.5 | T-04 |
| P1.8 | Class weights from train split only (D8) | L | H | P1.3 | T-05 |
| P1.9 | **Benchmarks on Colab**: (a) loader-only throughput, real cache, full augmentation, 2 workers; (b) GPU training throughput, VRAM, host RAM for each architecture at batch 64 FFT (synthetic batch is acceptable); (c) measure time to copy cache from Drive | C | H | P1.7 | T-15 |
| P1.10 | Apply the U2 gate: loader ≥ 1.2× the **fastest** architecture's training throughput. If met → CPU loader, U2 closed. If not → implement GPU-side augmentation (Kornia or custom) and repeat (b)/(a); add parity tests (Test Plan T-04.12) | C | H | P1.9 | Gate record |
| P1.11 | Recompute Tier time totals from measured throughput; apply the U1 tier-gating rule (TSED §4.10) | L | H | P1.9 | Updated estimates in this plan |
| P1.12 | Copy cache to Drive; confirm Colab-side hash match | C | H | P1.5 | T-17-class hash check |

**Implementation details**
- *Splitter:* group key = `group_id`; stratification label = `label`; after splitting assert zero group overlap across all split pairs and log per-class shares per split. Do not look at any model result before the split is accepted.
- *Cache builder:* never resize in place on the raw files; record original dimensions; any image not 600×450 is logged, not silently altered.
- *Loader benchmark protocol:* warm up 3 batches, time 50; report mean and min images/s; record CPU utilisation to see whether 2 workers are saturated.

**Completion criteria (M1):** T-01–T-05, T-19 pass; split accepted within the band (attempt log kept); cache hash identical across two builds and equal on Colab and Drive; benchmark record complete for loader and the three architectures; **U2 resolved** with the numeric gate result; Tier estimates recomputed; Appendix-A items #1, #2, #5, #10 resolved; `m1-done` tag.

**Contingencies:** split band fails for all tried seeds up to 10 attempts → stop and review the stratification approach (do not widen the band silently; record an amendment). Loader far below gate → GPU augmentation. Cache too large for Colab RAM (unlikely at ≈1.5 GB) → memory-map.

---

## Phase 2: Baselines and Pipeline Validation (→ M2)

**Objective:** a trustworthy model, training, and evaluation pipeline, validated by sanity tests before any comparison is made.

| Task | Description | Where | Assist | Depends on | Tests |
|---|---|---|---|---|---|
| P2.1 | Model factory: load V1 weights; replace head (Dropout 0.3 → Linear 7); build freeze maps and BN policy for FE/PFT/FFT (TRD §9.3–9.5) | L | H | P1.1 | T-06, T-07 |
| P2.2 | Parameter groups: head vs trainable backbone; weight-decay exclusion for bias/norm | L | H | P2.1 | T-06 |
| P2.3 | Training engine per TRD §10 (AMP, AdamW, warm-up + cosine per iteration, grad-clip after unscale, fixed budgets, no early stopping, best-val selection with tie-break) | L | H | P2.2, P1.7 | T-10, T-11 |
| P2.4 | Checkpointing: atomic `last.pt`, `best.pt`, auto-resume, config-hash guard, completion marker, retention (D31), RNG state restore | L | H | P2.3 | T-09, T-18 |
| P2.5 | Metrics and bootstrap engine (macro-F1 first, then full suite) on logits | L | H | P1.1 | T-08 |
| P2.6 | Evaluation script **with `--split val` only**; the test path exists but is gated (P2.7) | L | H | P2.5 | T-08 |
| P2.7 | Protocol gate: freeze writer, test-access guard, access log | L | H | P2.6 | T-14 |
| P2.8 | Majority-class baseline (analytic) and reporting stub | L | H | P2.5 | T-08 |
| P2.9 | CPU integration smoke on synthetic data (full pipeline, 2 epochs) | L | X→review | P2.3–P2.6 | T-10 |
| P2.10 | **E0 FE runs ×3** (ResNet50, DenseNet121, EfficientNet-B0) at defaults, seed 42 | C | H | P2.4, M1 | Run DoD |
| P2.11 | Sanity runs on real data: S0 overfit-one-batch ×3 architectures (T-11); label-shuffle FE ×3 (T-12) | C | H | P2.10 | T-11, T-12 |
| P2.12 | **E3 random-init baseline** (ResNet50, 60 epochs, LR 1e-3). A3 default applies (§1.2) | C | H | P2.4 | Run DoD |
| P2.13 | Duplicate-run determinism: rerun one FE config with the same seed on Colab | C | H | P2.10 | T-13 |
| P2.14 | Dry-run the Phase-5 flow using **val as a stand-in test set** (T-22); the real test file is not touched | L/C | H | P2.6, P2.7 | T-22 |
| P2.15 | Resume test on Colab: interrupt a run deliberately and resume | C | H | P2.4 | T-09 (Colab leg) |
| P2.16 | Resolve TRD Appendix A items #8, #11 | C | H | P2.1, P2.13 | Log |

**Completion criteria (M2):** all `L` tests T-03…T-12, T-14, T-18, T-23 pass; T-11 passes for all three architectures; T-12 shows chance-level val performance for all three; FE ×3 and E3 satisfy the Run DoD; every FE run beats the majority baseline on macro-F1 and balanced accuracy (PRD §11.1 floor); T-13 within ±0.02 macro-F1; Phase-5 dry run on val completes end-to-end; the test split file has not been read by any script except the gated evaluator (access log empty); `m2-done` tag.

**Contingencies:** T-12 above chance → assume leakage or label bug; stop and audit the splitter, label mapping, and class weights before continuing. T-13 outside tolerance → investigate non-deterministic ops (record warnings) before trusting small differences (this raises D33's practical-significance threshold only through an amendment).

---

## Phase 3: Fine-Tuning (→ M3)

**Objective:** complete the Tier-0 matrix on validation data and freeze the epoch budgets.

| Task | Description | Where | Assist | Depends on | Tests |
|---|---|---|---|---|---|
| P3.1 | Freeze-map verification on the real models for all 6 PFT/FFT combos (counts, BN modes, trainable fractions logged) | L/C | H | M2 | T-06, T-07 |
| P3.2 | **E0 PFT runs ×3** at defaults | C | H | P3.1 | Run DoD |
| P3.3 | **E0 FFT runs ×3** at defaults (DenseNet121 first VRAM check; apply batch-32 fallback protocol only on OOM, C6) | C | H | P3.1 | Run DoD |
| P3.4 | One FFT label-shuffle control (EfficientNet-B0, cheapest) | C | H | P3.3 | T-12 |
| P3.5 | Learning-curve review for all 9 E0 + E3 runs: train/val curves, best epochs, per-class recall | L | H | P3.2, P3.3 | T-24 |
| P3.6 | Selection-noise check (U3): record SD of val macro-F1 over the last 5 epochs per run | L | H | P3.5 | Note |
| P3.7 | Compile Tier-0 val table (R1 draft) | L | H | P3.5 | — |
| P3.8 | **One-time epoch-budget decision (IU-2).** Proposed measurable rule **[E, new]**: for each strategy, if the best epoch is ≥ 90% of the budget in ≥ 2 of 3 architectures → extend that strategy's budget by 50% for all architectures and rerun that strategy's runs; otherwise keep. Log the decision; budgets are then frozen | L | H | P3.5 | Decision record |
| P3.9 | Post-P3 review of **U11**: compare ResNet50 PFT vs FFT trainable fraction and val results; decide whether to add the PFT-lite variant (Tier 2) | L | H | P3.7 | Decision record |

**Completion criteria (M3):** 9 E0 runs + E3 satisfy Run DoD; T-12 FFT control passes; budgets frozen (decision logged, reruns done if triggered); val table drafted; all runs beat the majority baseline; U11 reviewed; `m3-done` tag.

**Fast-path exit:** if U1 forces the fast path, proceed to the freeze (§P4.12) after M3, with the E0 default runs as the "selected" configs.

**Contingencies:** FFT unstable (loss spikes/NaN) → check unscale/clip order and LR; drop only to the sweep's lower LR (3e-5) for that run, recording it as a sweep point rather than a silent change. A strategy where FE ≈ FFT within noise is a finding (H1), not a defect.

---

## Phase 4: Tuning, Ablations, Selection, and Freeze (→ M4)

**Objective:** complete Tier 1 (and Tier 2 as budget allows), select final configurations, then freeze the protocol.

| Task | Description | Where | Assist | Depends on | Output |
|---|---|---|---|---|---|
| P4.0 | **(Only if A1 approved)** seed-variance pilot: EfficientNet-B0 FE and FFT with seeds 43, 44; set tie margin = max(0.005, observed SD of val macro-F1). Otherwise skip and keep 0.005 | C | H | M3 | Tie margin record |
| P4.1 | **E1** FE head-LR sweep: extra LRs {3e-4, 3e-3} ×3 architectures (6 runs) | C | H | P4.0 | Runs |
| P4.2 | **E2** PFT/FFT backbone-LR sweeps: extra LRs {3e-5, 3e-4} ×2 strategies ×3 architectures (12 runs) | C | H | P4.0 | Runs |
| P4.3 | **Selection (C2):** for each architecture × strategy pick highest val macro-F1; ties within the tie margin → smaller LR; write the selected-config table (R1) and identify the **best validation config** (highest val macro-F1 among the 9 selected; ties → fewer parameters) | L | H | P4.1, P4.2 | R1 |
| P4.4 | **E4** imbalance ablation on the best config: unweighted CE; inverse-frequency (exponent 1.0); weighted sampler + unweighted CE (3 runs) | C | H | P4.3 | Runs |
| P4.5 | **U9 decision:** if any E4 variant beats exponent 0.5 by ≥ 0.02 val macro-F1 → document, decide on rerunning the Tier-0 matrix, record in change log | L | H | P4.4 | Decision record |
| P4.6 | **E5** leaky-split demonstration: best-config **architecture**, FFT at its selected LR, on `split_leaky_demo.csv` | C | H | P4.3 | Run (leaky val/test logits stored separately) |
| P4.7 | **Tier 2 (as budget allows, in this priority order):** E6 seeds 43/44 for the 9 selected configs (18 runs) → E7 high-res on best config → E9 ResNet50 V2 → U11 PFT-lite (if chosen) | C | H | P4.3 | Runs |
| P4.8 | **U5 decision and E8:** ConvNeXt-Tiny FE/PFT/FFT only if Tier 0+1 finished with budget to spare | C | H | P4.4 | Runs |
| P4.9 | Sanity re-check on the selected configs: no NaN; curves plausible; Run DoD | L | H | all runs | Log |
| P4.10 | **U6 window:** optional one-time threshold recalibration (and A2's melanoma-precision floors, if approved) based on val results only | L | H | P4.9 | Logged amendment |
| P4.11 | Run the **pre-freeze test suite** (Test Plan §4, `suite-pre-freeze`) | L/C | H | P4.10 | Suite report |
| P4.12 | **Protocol freeze:** write `protocol_freeze.json` (run list per C1: 9 selected configs + E3 + any E4/E7/E8/E9/E6 runs executed; Cmp-P1…P10; thresholds; status of A1–A3, U1–U11; hashes; commit). Verify the access log is empty. Tag `freeze` | L | H | P4.11 | Freeze record |

**Dependencies and ordering:** P4.0 → (P4.1, P4.2) → P4.3 → (P4.4, P4.6, P4.7) → P4.5 → P4.10 → P4.12. E6 runs **must finish before the freeze** because the freeze lists the runs to be evaluated; they never affect selection (D32).

**Completion criteria (M4):** all planned sweep runs satisfy Run DoD; R1 complete; best validation config recorded; U9 resolved with a recorded decision; E5 done; Tier-2 items either done or explicitly recorded as not executed; U5/U6 recorded; pre-freeze suite green; `protocol_freeze.json` exists and verifies; test access log still empty; `freeze` tag set.

**Contingencies:** sweep produces a clearly divergent run → keep it in the table as a data point, not deleted. Colab quota exhausted → apply tier-gating (drop Tier 2, then DenseNet121 sweeps) and record it in the freeze file.

---

## Phase 5: Final Evaluation (→ M5)

**Objective:** one-shot, gated test evaluation and statistics.

| Task | Description | Where | Assist | Depends on | Tests |
|---|---|---|---|---|---|
| P5.1 | Verify freeze (hashes, commit, run list); gate opens only if valid (T-14) | L/C | H | M4 | T-14 |
| P5.2 | Compute test logits from each frozen run's `best.pt` (inference at batch 128, fp16) | C | H | P5.1 | T-23 |
| P5.3 | Metric suite per run (TSED §3.2) and lesion-cluster bootstrap CIs, B = 2,000 | L | H | P5.2 | T-08 |
| P5.4 | Paired comparisons **Cmp-P1…P10** with the D33 labels (better / marginal / indistinguishable); anything else labelled exploratory | L | H | P5.3 | T-08 |
| P5.5 | Efficiency measures: params, trainable %, epoch time (from logs), inference throughput, peak memory | C | H | P5.2 | T-15 |
| P5.6 | E5: leaky-split model metrics on the leaky test set only | L/C | H | P5.1 | T-14 |
| P5.7 | Seed spread table (E6) if executed; E10 ensemble/calibration from saved logits if budget allows (temperature fitted on val only) | L | H | P5.3 | T-08 |
| P5.8 | Success-criteria check against the (possibly recalibrated) thresholds; melanoma precision reported (A2 default) | L | H | P5.3 | — |
| P5.9 | Generate tables R2–R6 by script from run directories only; close the access log | L | H | P5.3–P5.8 | T-20 |

**Completion criteria (M5):** access log shows exactly one `first` entry per frozen run set and no unexplained `repeat` entries; R2–R6 generated deterministically from run directories (rerun gives identical output); CIs present for every headline metric; Cmp-P1…P10 reported with labels; success table filled with point estimates and CIs; no code change in gated modules since the freeze (commit check); `m5-done` tag.

**Contingency:** if a bug is found after test evaluation, follow the invalidation protocol (Test Plan §5): metrics bugs are fixed and recomputed from stored logits; model-affecting bugs require reruns and are labelled post-hoc in the report.

---

## Phase 6: Analysis and Reporting (→ M6)

**Objective:** explain the results, document limitations, and close the project.

| Task | Description | Where | Assist | Depends on | Tests |
|---|---|---|---|---|---|
| P6.1 | Grad-CAM: best FFT model per architecture (plus FE contrast for one); 4 highest-confidence correct and 4 misclassified test images per class, fixed seed | C or L | X→review | M5 | T-21 |
| P6.2 | Embedding analysis: FE (ImageNet) vs fine-tuned features on the val set; t-SNE (PCA init, perplexity 30, fixed seed) + 5-NN accuracy + silhouette | L | H | M5 | T-21 |
| P6.3 | Error analysis: dominant confusion pairs; melanoma false negatives by `dx_type`, localization, age band (descriptive) | L | H | M5 | — |
| P6.4 | Shortcut inspection: review Grad-CAM for border/ruler/vignette reliance; (Tier 2) centre-crop vs full-image comparison | L | H | P6.1 | — |
| P6.5 | Figures exported as **PNG files** (downloadable), consistent naming | L | X | P6.1–P6.4 | — |
| P6.6 | Final report: findings against H1–H5 and LO-1…LO-7; limitations (patient-level leakage, two clinical sites, shortcuts); intended-use disclaimer; deviations log | L | H | P6.1–P6.5 | — |
| P6.7 | Documentation consistency review: IDs resolve across PRD/TRD/TSED/plans; Master Configuration ↔ default config parity (T-17); update TRD change log with C1–C6, D31–D35 and any amendments | L | H | P6.6 | T-17, doc checklist |
| P6.8 | Fresh-environment dry run (NFR-02): new Colab runtime → clone → one FE smoke run → results within tolerance | C | H | P6.7 | T-13 (fresh leg) |
| P6.9 | Release: tag `m6-done`; archive reports and manifests | L | H | P6.8 | — |

**Completion criteria (M6):** each LO-1…LO-7 mapped to evidence in the report; each hypothesis H1–H5 stated as supported / not supported / inconclusive with reasoning; every reported number traceable to a run directory (T-20); documentation checklist passes; fresh-environment dry run within ±0.02 macro-F1; deviations (including A1–A3 outcomes) recorded; `m6-done` tag.

---

## 5. Execution Sequence (Colab session plan)

Sizes follow TRD §18 and become authoritative after P1.11. A session is a queue that should finish within one Colab connection **[E]**.

| Step | Session content | Depends on | GPU time **[E]** |
|---|---|---|---|
| S1 | P0.4–P0.7 (environment, weights) and P1.9 benchmarks | M0 for data | ≈ 0.5 h |
| S2 | P2.10 FE ×3; P2.11 sanity runs; P2.13 duplicate run | M1 | ≈ 0.5–1 h |
| S3 | P2.12 E3 baseline; P2.15 resume test | S2 | ≈ 0.5–0.7 h |
| S4 | P3.2 PFT ×3 | M2 | ≈ 0.3–0.6 h |
| S5 | P3.3 FFT ×3; P3.4 shuffle control | S4 | ≈ 0.6–1.2 h |
| S6 | P4.0 (if approved); P4.1 E1 | M3 | ≈ 0.5–1 h |
| S7–S8 | P4.2 E2 (12 runs, split across two sessions) | S6 | ≈ 2.5–4 h |
| S9 | P4.4 E4; P4.6 E5 | P4.3 | ≈ 1–1.5 h |
| S10–S12 (Tier 2) | P4.7 E6 seeds (18 runs) → E7 → E9 → (E8 if U5) | P4.3 | ≈ 6–8 h |
| S13 | P5.2 test inference; P5.5 efficiency | M4 | < 0.5 h |
| S14 | P6.1 Grad-CAM (if CPU too slow); P6.8 dry run | M5 | < 1 h |

**Fast path:** S1–S5, then P4.12 freeze, S13, S14.

---

## 6. Milestones and Measurable Completion Criteria

| Milestone | Gate (all must hold) | Evidence |
|---|---|---|
| M0 | Workspace and data verified (§P0 criteria) | Lock files, `data_manifest.json`, checklist log |
| M1 | Data pipeline verified; U2 gate numerically resolved | T-01–T-05, T-19; benchmark record; cache hash match |
| M2 | Pipeline validated; FE ×3 and E3 done; sanity tests pass | T-03…T-12, T-14, T-18, T-23 green; T-13 within ±0.02; access log empty |
| M3 | Tier-0 matrix complete on val; budgets frozen | 9 runs + E3; decision record |
| M4 | Selection complete; protocol frozen | R1; U9 decision; `protocol_freeze.json`; `freeze` tag |
| M5 | Test evaluation complete and gated | Access log; R2–R6; Cmp-P1…P10 |
| M6 | Analysis, report, documentation consistency, fresh-environment dry run | Report; T-17, T-20; `m6-done` |

---

## 7. Risks and Triggers (implementation view)

| Risk (PRD ID) | Trigger | Response |
|---|---|---|
| R-01 Colab disconnects | Run interrupted | Auto-resume; shorten queues; check Drive free space (T-18) |
| R-02 Input pipeline starves GPU | Gate fails in P1.10 | GPU-side augmentation; re-benchmark |
| R-03 Small-class noise | Wide CIs | Report as-is; U4 CV only on final configs if budget remains |
| R-04 Residual leakage | T-19 finds near-duplicates across splits | Report counts; do not edit splits after the fact (amendment + full rerun if material) |
| R-06 Tuning leaks into test | Any early read of the test file | Treat as Blocker; label results post-hoc; audit the access log |
| R-07 Scope creep | Task not traceable to a goal/LO | Drop it (NFR-10) |
| R-08 Estimates wrong >2× | P1.11 shows measured > 2× | Apply tier-gating (TSED §4.10) |
| R-09 Download blocked | P0.5 fails | Manual Drive upload |
| Storage | Drive free < 3 GB at queue start | Stop queue; clean per D31; consider deleting raw archives (keep hashes) |

---

## 8. Traceability: Requirements → Tasks

| Requirement | Tasks |
|---|---|
| FR-01, FR-02 | P0.5, P1.2 |
| FR-03, FR-04, FR-06 | P1.3, P1.4 |
| FR-05 | P1.5, P1.12 |
| FR-07–FR-11 | P2.1, P2.2, P2.12, P4.8 |
| FR-12–FR-15 | P2.3, P2.4, P3.x, P4.1, P4.2 |
| FR-16–FR-20 | P2.5–P2.8, P5.x |
| FR-21–FR-24 | P6.1–P6.4, P5.7 |
| FR-25, FR-26 | P1.1, P2.4, §3.3 |
| FR-27 | P6.7 |
| NFR-01, NFR-02 | P2.13, P6.8 |
| NFR-03, NFR-04 | P1.9, P2.15 |
| NFR-05 | P1.3, P1.6, P2.11, P4.12 |
| NFR-08 | P5.9 |
| NFR-10 | §7 scope-creep trigger |

---

## 9. Change Log

| Version | Date | Change | Justification |
|---|---|---|---|
| 1.0 | 2026-12-08 | Initial draft | n/a |

Additions made here that need your confirmation (none alters a TRD/TSED decision): **IU-2** epoch-budget rule (P3.8); **Fast path** definition (§1.3); default-if-undecided handling for A1–A3 (§1.2); `suite-pre-freeze` gate (P4.11); rule that no gated-module code change may occur between freeze and test pass (§3.5).
