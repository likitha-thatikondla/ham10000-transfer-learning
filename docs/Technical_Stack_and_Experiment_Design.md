# Technical Stack and Experiment Design
## Transfer Learning for Medical Image Classification Using HAM10000

| Field | Value |
|---|---|
| Version | 1.0 (draft for approval) |
| Date | 2026-12-08 |
| Authority | `PRD.md` v1.0 and `TRD.md` v1.0 are the **source of truth**. This document preserves every decision in TRD §20.1 (D1–D30) and every open item in TRD §20.2 (U1–U10). |
| Replaces | The separately planned *Tech Stack*, *CNN Architecture Selection and Justification*, *Evaluation Strategy*, and *Critical Technical Decisions* documents. The Implementation Plan, Test Plan, and Roadmap remain separate. |
| Contains | Specifications and rationale only. **No implementation code.** |

### How to read this document
- **IDs from upstream** keep their names: `FR-/NFR-/H/LO/R-` (PRD), `D/U/T-/E` (TRD). IDs introduced here: **C-n** (clarification that adds precision but changes no decision), **G-n** (gap/conflict found), **A-n** (proposed amendment requiring your approval), **D31–D35** (new non-conflicting decisions), **U11** (new open question). All are collected in §5–§6.
- To avoid repetition, details already fixed in the TRD are referenced by section, not restated, except in the **Master Configuration Reference (§4.1)**, which deliberately gathers every implementation parameter in one place.
- Evidence tags: **[F]** fact recalled from documentation (not re-fetched; see TRD App. A), **[L]** literature-supported (verify citation), **[E]** estimate/assumption/judgment, **[D]** project decision.

### Status summary of the consistency review (details in §5)
- **No upstream decision is overridden.** Six clarifications (C1–C6) and five new decisions (D31–D35) fill gaps without changing outcomes.
- **Three amendments are proposed and need your approval** because they touch upstream text: **A1** (seed-variance pilot to calibrate sweep tie-breaking), **A2** (melanoma precision companion to the melanoma-recall target), **A3** (NFR-03 run-time exception for the random-init baseline).
- **One new open question (U11):** ResNet50 "partial" fine-tuning unfreezes ≈64% of backbone parameters, weakening the PFT-vs-FFT contrast for that architecture.

---

# 1. Tech Stack

## 1.1 Principles
1. **Colab-first compatibility:** use the preinstalled PyTorch stack; never upgrade it in Colab (TRD §15).
2. **Minimal dependency surface:** every package must serve a named requirement; if torchvision or scikit-learn already does the job, nothing else is added (NFR-10).
3. **Offline-capable artifacts:** all experiment records are plain files that survive Colab resets via Drive.
4. **Local–Colab parity:** CPU-only laptop environment mirrors Colab's major versions so unit tests mean something.

## 1.2 Selected stack

| Layer | Choice | Version policy | Justification (beyond TRD §17) |
|---|---|---|---|
| Language | Python | Match Colab's interpreter major.minor; laptop venv uses the same | A mismatched interpreter is the most common source of "works in Colab, fails locally" |
| Deep learning | PyTorch | Use the Colab-preinstalled build; local = same major.minor, **CPU wheel** | Preinstalled build is already matched to Colab's CUDA driver; upgrading risks breaking it |
| Models, weights, transforms | torchvision | Floor: ≥ 0.16 **[F, verify]** (stable `transforms.v2`; weight-enum API exists from 0.13) | Provides all four architectures and ImageNet weights with one import |
| Splitting, metrics, t-SNE | scikit-learn | Floor: ≥ 1.0 **[F]** (`StratifiedGroupKFold` introduced in 1.0) | Group-aware stratified split is the one non-trivial algorithm we need; avoid re-implementing |
| Tabular/array | NumPy, pandas | Colab-preinstalled | Manifests, cache arrays, result tables |
| Imaging | Pillow | Colab-preinstalled | Lanczos resize in cache build; one-off cost |
| Config | PyYAML + plain config objects | Latest compatible | See TRD D25/§15; inspectable, no framework |
| Plotting | matplotlib | Colab-preinstalled | Scripted, reproducible figures (downloadable images, consistent with your output preference) |
| Explainability | `pytorch-grad-cam` | Pin after a per-architecture smoke test (TRD App. A #12) | Handles all four architectures; manual-hook fallback (TRD §14) |
| Tracking | CSV/JSON per run; TensorBoard optional | n/a | Free and durable |
| Testing | pytest | Latest compatible | Runs on laptop CPU |
| Lint/format | ruff (optional) | Latest | Single fast tool; skip if it slows you |
| Source control | Git + GitHub (private repo acceptable) | n/a | Colab clones a pinned commit |
| Persistence | Google Drive | Free tier quota **[E]** ~15 GB shared | See storage budget, §4.8 |
| Assistant | Codex (limited access) | n/a | See §1.5 |

**Version pinning protocol [D]:** the TRD deliberately asserts no version numbers because they cannot be verified from here (TRD §17). The "versions where relevant" requested are therefore expressed as **compatibility floors** (above) plus a **Phase-0 capture rule**: on the first Colab session, record Python, PyTorch, torchvision, CUDA, cuDNN, scikit-learn, NumPy, pandas, Pillow versions into `requirements-colab.lock`; build the laptop environment from the same numbers; add `pytorch-grad-cam` and any other extras with exact versions after the smoke test. Any later Colab runtime change triggers re-running unit test T-13 (duplicate-run determinism) before further experiments.

## 1.3 Environment allocation (what runs where)

| Task | Laptop (CPU, 16 GB) | Colab T4 | Rationale |
|---|---|---|---|
| Dataset download/verify, hashing | ✔ (or Colab, U8) | ✔ | Whichever has the faster link |
| Split generation | ✔ | — | Deterministic, seconds; commit manifest |
| Cache build (≈2–5 min **[E]**) | ✔ preferred | ✔ fallback | Do once; verify SHA-256; store on Drive |
| Unit/integration tests (T-01…T-10) | ✔ | — | CPU-only by design |
| Training and GPU inference | — | ✔ | All GPU work |
| Metrics, bootstrap, comparison tables | ✔ | ✔ | Pure NumPy/scikit-learn on saved logits |
| Grad-CAM, t-SNE, plots | ✔ (small subsets, CPU) | ✔ | Grad-CAM on ~100 images per model is feasible on CPU; use Colab if slow |
| Intel Arc iGPU | **Not used** | — | D27 |

Dependency groups: `requirements-core` (NumPy, pandas, scikit-learn, Pillow, PyYAML, matplotlib), `requirements-torch` (preinstalled in Colab; CPU wheel locally), `requirements-extras` (pytorch-grad-cam, tensorboard, pytest, ruff). Colab installs only what is missing from `core` and `extras`.

## 1.4 Practical Colab specifics

- **Weights download:** torchvision downloads ImageNet weights on first use. Point the weight cache to a Drive folder (D35) so each session reuses them; record each weight file's SHA-256 in `env.json`.
- **Runtime hygiene:** verify GPU is a T4 at session start and record it (TRD §3); if a different GPU is assigned, continue but flag timings as non-comparable.
- **Session routine:** exactly as TRD §3 (mount → clone pinned commit → install missing extras → copy cache locally → verify checksum → launch/resume). Never run training from a Drive path.
- **Multiple runs per session:** a queue script runs a list of configs sequentially, skips completed runs (marker file), and auto-resumes interrupted ones (TRD §10.1). Keep the queue short enough that a disconnect costs ≤ 1 run plus ≤ 1 epoch.

## 1.5 Codex usage policy [D]

| Delegate to Codex (then review line-by-line) | Never delegate |
|---|---|
| Repo scaffolding, boilerplate modules, CLI argument plumbing | Splitting logic, BN/freeze policy, test-access guard, metric definitions |
| Draft unit tests from the TRD §19 table | Choosing hyper-parameters, thresholds, or interpreting results |
| Plot formatting, docstrings, README | Any change to a TRD decision |

Reason: the correctness-critical parts are exactly the parts where a plausible-looking bug silently invalidates results (leakage, BN mode, test access); these deserve your direct authorship and the T-02/T-05/T-07/T-14 tests. With limited Codex access, spend it on boilerplate, not on design.

## 1.6 Explicitly not adopted
Lightning/fastai (hide the loop; LO-7), Hydra, W&B/MLflow, Albumentations, `timm` (adopt only if a Tier-2 need arises), TensorFlow, `torch.compile`, paid GPUs/storage, any CI service. Reasons per TRD §17; revisit only through the change log.

---

# 2. CNN Architecture Selection and Justification

## 2.1 How many architectures?

**Decision (preserves D9): three core architectures; one optional gated fourth (U5).**

| Option | Tier 0+1 runs | Approx. GPU time **[E]** | Learning value | Verdict |
|---|---:|---|---|---|
| 1 architecture | 9 + 5 shared | ≈ 2–3 h | Strategies compared, but nothing about architecture dependence; no paired architecture comparison | Too thin for LO-3 / H3 |
| 2 architectures | 18 + 5 | ≈ 4–6 h | One architecture contrast, easily confounded | Marginal |
| **3 architectures** | **27 + 5 = 32** | **≈ 6–9 h** | Three pairwise contrasts across distinct design families; enough to test H3 | **Selected** |
| 4 architectures | 36 + 5 = 41 | ≈ 8–12 h | Fourth adds a BN-free design but ~+28% compute and one more comparison to interpret | Optional (U5) |

Run counts follow TRD §12: per architecture, 3 (E0) + 2 (E1) + 4 (E2) = 9 runs; shared runs = E3 (1) + E4 (3) + E5 (1) = 5. Time ranges are **[E]**, pending the Phase-1 benchmark.

## 2.2 Candidate pool and scoring

Scores (1–5) are **judgment [E]**, recorded to make the reasoning auditable; they document the choice already fixed in D9 rather than driving it.

| Criterion (weight) | Meaning |
|---|---|
| Design diversity (25) | Adds a *different* inductive bias to the set |
| T4/16 GB fit (25) | Trains comfortably at batch 64, fp16, 224 px |
| Learning value (20) | Illuminates something specific about transfer (e.g., BN behaviour, feature reuse) |
| Medical-imaging track record **[L]** (15) | Widely used as a transfer backbone in medical imaging |
| Tooling (15) | Torchvision weights and standard input size, no extra dependency |

| Candidate | Div. | Fit | Learn | Track | Tool | Weighted score | Outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| EfficientNet-B0 | 5 | 5 | 4 | 4 | 5 | **4.65** | Core |
| DenseNet121 | 5 | 4 | 4 | 5 | 5 | **4.55** | Core |
| ResNet50 | 4 | 4 | 5 | 5 | 5 | **4.50** | Core |
| ConvNeXt-Tiny | 4 | 3 | 4 | 2 | 5 | 3.60 | Gated (U5) |
| InceptionV3 | 3 | 3 | 3 | 4 | 4 | 3.30 | Excluded: 299 px convention breaks uniform 224 pipeline |
| MobileNetV3-Large | 2 | 5 | 2 | 2 | 5 | 3.20 | Excluded: redundant with EfficientNet (depthwise + SE family) |
| ResNet18 | 1 | 5 | 2 | 3 | 5 | 3.10 | Excluded: same family as ResNet50 |
| VGG16 | 2 | 2 | 2 | 3 | 5 | 2.60 | Excluded: ≈138 M parameters mostly in FC layers |

**Reading the table honestly:** the top three are within 0.15 of each other, so their *order* is not meaningful; the point is that they are mutually non-redundant and cheap. ConvNeXt-Tiny scores below them yet remains a candidate for a **different reason**: it is the only option that removes BatchNorm, which sharpens LO-2 (BN behaviour). ResNet50 dominates ConvNeXt-Tiny on every criterion except diversity ties, so ConvNeXt's inclusion would rest purely on that contrast — which is why it is gated, not default.

## 2.3 Shortlisted architecture profiles

| | ResNet50 | DenseNet121 | EfficientNet-B0 | ConvNeXt-Tiny (gated) |
|---|---|---|---|---|
| Parameters, ImageNet head **[F]** | ≈25.6 M | ≈8.0 M | ≈5.3 M | ≈28.6 M |
| Params with 7-class head **[E]** | ≈23.5 M | ≈7.0 M | ≈4.0 M | ≈27.8 M |
| Compute at 224 px, GFLOPs **[F, verify]** | ≈4.1 | ≈2.8 | ≈0.39 | ≈4.5 |
| Pooled feature dim | 2048 | 1024 | 1280 | 768 |
| Normalization | BatchNorm | BatchNorm | BatchNorm | LayerNorm |
| Inductive bias | Residual identity paths | Feature reuse via concatenation | Depthwise + squeeze-excite, compound-scaled | Large-kernel depthwise, transformer-style blocks |
| Torchvision top-1 (V1 recipe) **[F, verify]** | 76.13% | 74.43% | 77.69% | 82.52% |
| Practical risk **[E]** | `layer4` is most of the backbone | Concatenation raises activation memory; slowest per image | Depthwise convs under-utilise tensor cores; BN sensitive at small batch; stochastic depth active in trainable blocks | LR sensitivity; fewer medical-imaging precedents |

ImageNet top-1 is **not** a selection criterion: it measures a different task, and higher ImageNet accuracy does not guarantee better transfer **[L]** (Kornblith et al., 2019).

## 2.4 Adaptation methodology

All architectures share one protocol so differences are attributable (TRD D12, §9–§11). The ladder below also fixes *what to inspect at each stage*:

| Stage | Purpose | Trainable | BN mode | Default LR (TRD §10) | Epochs | Monitor / expected signature **[E]** |
|---|---|---|---|---|---:|---|
| S0 Sanity | Pipeline correctness | Head only, 1 batch | Frozen = eval | 1e-3 | n/a | T-11 overfit-one-batch; T-12 label-shuffle ≈ chance |
| S1 FE | Quality of frozen ImageNet features (linear probe) | Head | Backbone eval | head 1e-3 | 15 | Fast convergence, early plateau; underfits minority classes |
| S2 PFT | Adapt late, task-specific layers | Head + last stage(s) (TRD §9.4) | Frozen eval / trainable train | backbone 1e-4, head 1e-3 | 25 | Val F1 above FE; slight train–val gap |
| S3 FFT | Full adaptation | All | Train | backbone 1e-4, head 1e-3 | 30 | Highest capacity; watch train–val gap on df/vasc |
| S4 Control | Value of pretraining | All, random init, ResNet50 | Train | 1e-3 single group | 60 | Slower convergence, lower minority-class recall (H5) |

**Why discriminative learning rates (head 10× backbone) [D]:** the new head is randomly initialised and must move quickly, while pretrained weights should be nudged, not overwritten; two groups capture this at minimal complexity. **Why warm-up + cosine:** early fine-tuning gradients are large and noisy; warm-up protects pretrained features, cosine removes a decay hyper-parameter. **Why not gradual unfreezing / layer-wise LR decay:** more hyper-parameters and interactions than the learning objectives need (TRD §9.4).

### 2.4.1 Feature-extraction specifics
- Backbone runs in eval mode with gradients disabled; only the head receives updates. Data augmentation stays **on** for FE so strategies differ only in what is trainable, not in what data they see.
- A cached-feature linear probe (no augmentation) would be faster but changes the data seen; **not used** to preserve protocol identity.
- FE's embedding is the pure ImageNet embedding and is reused as the "before" side of the embedding analysis (TRD §14).

### 2.4.2 Fine-tuning specifics
- **PFT boundaries** exactly as TRD §9.4. Note the trainable-parameter fraction varies by architecture and is reported as a covariate; see U11 for the ResNet50 caveat.
- **FFT** applies one backbone LR to all pretrained layers; no layer-wise decay.
- **Freeze order of operations:** set trainability → build parameter groups from *trainable* parameters only → apply BN policy → verify with T-06/T-07 before the first epoch.

## 2.5 Architecture-specific cautions and fallbacks

| Architecture | Caution | Fallback (documented, not silent) |
|---|---|---|
| ResNet50 | PFT unfreezes ≈64% of backbone parameters **[E]** → PFT ≈ FFT, undermining H2 interpretation | U11: optional PFT-lite variant (final bottleneck only); report trainable fraction regardless |
| DenseNet121 | Highest VRAM at batch 64 under FFT **[E]** | Batch 32 with unchanged LR (C6/D-decision in §4.7); log effective BN batch |
| EfficientNet-B0 | Depthwise + BN: sensitive to batch statistics; stochastic depth (torchvision default) active in trainable blocks | Keep batch ≥ 32; if FFT is unstable, first check LR (3e-5), not architecture settings |
| ConvNeXt-Tiny | LayerNorm → BN policy moot; may prefer lower LR | Same sweep grid; no special-casing unless a diverged run shows it |

## 2.6 Expected behaviour mapped to hypotheses

| Hypothesis | What would **support** it | What would **falsify / qualify** it |
|---|---|---|
| H1 FT ≫ FE | FFT/PFT macro-F1 exceeds FE with ΔCI excluding 0 and Δ ≥ 0.02 (§3.5) in ≥2 of 3 architectures | FE within noise of FT: would imply ImageNet features already suffice at this resolution/size |
| H2 FFT ≥ PFT, maybe within CI | Δ(FFT−PFT) small or CI spanning 0 | FFT clearly worse than PFT (overfitting) or clearly better |
| H3 strategy gap > architecture gap | Spread across strategies within an architecture exceeds spread across architectures within a strategy | Architecture spread dominant |
| H5 pretraining gap larger for minority classes | Scratch lags most on df/vasc/akiec recall | Uniform gap, or no gap (note: per-class CIs are wide, §3.6; treat as exploratory) |

---

# 3. Evaluation Strategy

## 3.1 Data roles and evaluation principles

| Set | Role | Used for | Never used for |
|---|---|---|---|
| Train (≈71.4%) | Fitting | Gradients, class-weight counts | Reporting performance |
| Val (≈14.3%) | **Selection set** | Per-epoch checkpoint choice, LR sweep choice, threshold recalibration (U6), temperature fitting (E10) | Final claims (optimistic by construction) |
| Test (≈14.3%) | **Final report set** | One-shot evaluation after protocol freeze | Any decision |
| Leaky demo split | Demonstration only | E5 | Selection, headline claims |

Principles: (1) test is touched once, mechanically gated (TRD §13.4); (2) image is the prediction unit, lesion is the resampling unit (D4); (3) imbalance-aware metrics are primary; (4) every headline number carries a CI; (5) reported differences must exceed noise.

## 3.2 Metrics

Computed from saved fp32 logits (softmax probabilities), argmax decision, **no threshold tuning** in primary results (TRD §8).

| Metric | Use | Why | Interpretation caution |
|---|---|---|---|
| **Macro-F1** | Primary (selection + comparison) | Each of 7 classes counts equally, so 115-image `df` matters as much as `nv` | Noisy for tiny classes; always read with per-class table |
| Balanced accuracy | Secondary | Macro recall, intuitive per-class hit rate | Ignores precision |
| Per-class P/R/F1 + support | Diagnostic | Locates failure | `df`, `vasc` supports ≈16–20 in test |
| **Melanoma recall, specificity, precision** | Safety-critical class | Missed melanoma is the costliest error | Recall alone is gameable by over-predicting melanoma; always shown with precision (see A2) |
| Macro AUROC (OvR), macro PR-AUC | Threshold-free ranking quality | PR-AUC is informative under imbalance | AUROC can look high while minority precision is poor |
| MCC | Single robust scalar | Insensitive to class prior | Less intuitive; supporting only |
| Accuracy | Context | Baseline = 66.95% (majority) | Never used for ranking |
| NLL (log-loss) | Probability quality | Penalises overconfidence | Weighted training shifts calibration |
| Confusion matrices | Raw + row-normalised | Shows nv↔mel, bkl↔nv confusions **[E]** | Row-normalised hides small supports |
| ECE (Tier 2) | Calibration | Trust in probabilities | Needs val-fitted temperature only |

**Selection vs reporting [D]:** selection uses macro-F1 on val only; test results are reported with the full suite.

## 3.3 Validation-phase procedure (before protocol freeze)

| Step | Action | Output |
|---|---|---|
| V1 | Per-epoch logging (TRD §10.2) | `metrics.csv` |
| V2 | On completion, reload `best.pt` and write val logits | `val_logits.npz` |
| V3 | Sweep selection per architecture × strategy: highest val macro-F1; tie rule per TRD §11 (and A1 if approved) | Selected-config table |
| V4 | Sanity gates: T-11, T-12, T-13; every run beats majority baseline on macro-F1 and balanced accuracy (PRD §11.1 floor) | Pass/fail log |
| V5 | Ablations E4/E5/E7/E9 on the **best validation config** (C2) | Ablation table |
| V6 | Optional single recalibration of thresholds (U6) | Logged amendment |
| V7 | Write `protocol_freeze.json` listing the runs to evaluate (C1) | Freeze record |

## 3.4 Test-phase procedure (after freeze)

1. Gate verifies `protocol_freeze.json`, hashes, and commit; refuses otherwise; appends to the access log (TRD §13.4).
2. Compute test logits from each frozen run's `best.pt`.
3. Compute the metric suite, then lesion-cluster bootstrap CIs (B = 2,000).
4. Compute the pre-specified paired comparisons (§3.5).
5. Measure efficiency (parameters, trainable fraction, epoch time, inference throughput, peak memory).
6. Run post-hoc descriptive analyses (Grad-CAM, embeddings, error analysis). These **interpret** results; no model, threshold, or protocol may change as a consequence. Anything that does is a labelled post-hoc amendment.

## 3.5 Statistical methodology and comparison criteria

**Uncertainty:** lesion-level cluster bootstrap, percentile 95% CI, NaN-aware (TRD §13.3).

**Paired comparisons:** identical resampled lesion sets for both models; report Δ and ΔCI for macro-F1 and melanoma recall.

**Pre-specified comparison family (C4/D34)** — fixed here to prevent post-hoc comparison shopping:

| ID | Comparison | Addresses |
|---|---|---|
| P1–P3 | FFT vs FE, per architecture | H1 |
| P4–P6 | FFT vs PFT, per architecture | H2 |
| P7–P9 | Architecture pairs (ResNet50 / DenseNet121 / EfficientNet-B0) at the strategy with the best mean val macro-F1 | H3 |
| P10 | Selected ResNet50 FFT vs random-init baseline (E3) | H5, G4 |

Ten comparisons at 95% means ≈0.5 spurious "significant" results are expected if all differences were zero **[E, arithmetic]**. Intervals are therefore left unadjusted but interpreted by the rule below, and any comparison outside P1–P10 is labelled *exploratory*.

**Interpretation rule (D33, adds to TRD §13.3's "ΔCI excludes 0"):**

| Situation | Label |
|---|---|
| ΔCI excludes 0 **and** \|Δ\| ≥ 0.02 macro-F1 | Better / worse |
| ΔCI excludes 0 but \|Δ\| < 0.02 | Marginal: below the same-seed repeatability tolerance (NFR-01, ±0.02), report but do not rank |
| ΔCI includes 0 | Indistinguishable; prefer cheaper model (fewer parameters/less compute) |

**Seeds (C3/D32):** the frozen seed-42 run of each selected configuration is the **headline** model. E6 adds seed 43/44 runs reported as mean ± SD of point estimates; paired bootstrap uses seed 42 only. The best seed is never promoted to headline.

**Leakage demonstration (E5):** reports the leaky-split model's metrics on the leaky test set beside the valid-split metrics of the same architecture/strategy. The two test sets differ, so the comparison is a **demonstration**, not a controlled estimate; do not evaluate the leaky-trained model on the valid test set (its training set contains lesions from that test set).

## 3.6 Statistical resolution (what the test set can and cannot tell us)

| Quantity | Approx. test support | Consequence **[E, arithmetic]** |
|---|---:|---|
| nv / mel / bkl | ≈960 / 159 / 157 | Recall CI half-width ≈ ±0.07 at p ≈ 0.7 (mel, ignoring lesion clustering) |
| bcc / akiec | ≈73 / 47 | ±0.10–0.14 |
| vasc / df | ≈20 / 16 | Wilson 95% CI for observed recall 0.75 on n = 16 is roughly 0.51–0.90 |
| Macro-F1 | all | Individual CI half-width likely ≈ ±0.04–0.06 **[E, guess]**; paired Δ intervals narrower because errors correlate |

Lesion clustering widens all intervals slightly. Therefore: no ranking on `df`/`vasc` metrics, and H5 conclusions at class level are exploratory.

## 3.7 Measurable success criteria

Values are PRD §11.1 (provisional **[E]**; recalibration only per U6, before freeze).

| Metric (best configuration, test) | Minimum | Target | Stretch |
|---|---:|---:|---:|
| Macro-F1 | ≥ 0.60 | ≥ 0.70 | ≥ 0.78 |
| Balanced accuracy | ≥ 0.65 | ≥ 0.75 | ≥ 0.82 |
| Melanoma recall | ≥ 0.60 | ≥ 0.70 | ≥ 0.80 |
| Macro AUROC | ≥ 0.90 | ≥ 0.95 | ≥ 0.97 |
| Accuracy (secondary) | ≥ 0.80 | ≥ 0.85 | ≥ 0.89 |

How a target is judged: the **point estimate** meets the threshold; the CI is reported beside it, and the report states when the CI straddles the threshold. Process criteria (PRD §11.2–11.3) become a checklist: ten pre-specified comparisons computed; E3 and E5 reported; one qualitative analysis with a documented failure mode; duplicate-run check within ±0.02; each LO mapped to evidence.

**If a target is missed — diagnose, never move the goalposts:** (1) check train vs val curves for under/overfitting; (2) inspect per-class recall and the confusion matrix; (3) re-verify T-06/T-07 (freeze/BN) and T-05 (weights); (4) verify the cache and label order (T-03); (5) consider only pre-registered levers (LR sweep, E4, E7); (6) report the shortfall as a finding.

## 3.8 Reporting templates

| Item | Content |
|---|---|
| Table R1 | Selected configs: architecture, strategy, LR, best epoch, val macro-F1 |
| Table R2 | Test headline metrics + 95% CI per selected config and baselines (majority, E3) |
| Table R3 | Per-class P/R/F1 + support + CI |
| Table R4 | P1–P10: Δ, ΔCI, label (§3.5) |
| Table R5 | Efficiency: params, trainable %, epoch time, throughput, peak memory |
| Table R6 | Ablations (E4, E5, E7, E9) and seed spread (E6) |
| Figures | Confusion matrices; learning curves; Grad-CAM panels; embedding plots + 5-NN/silhouette; reliability diagram (if E10) |
| Mapping | Every number → run directory (NFR-08) |

## 3.9 Validity threats and how evaluation addresses them

| Threat | Handling |
|---|---|
| Leakage via lesions | Lesion-grouped split (D3); T-02; E5 demonstrates the effect |
| Patient-level / near-duplicate leakage beyond lesion IDs | Not preventable (no patient ID); disclosed (TRD §5) |
| Selection-set optimism | Val numbers never used for claims; test one-shot |
| Tuning on test | Freeze gate and access log (D22); T-14 |
| Small-class noise | CIs, no class-level ranking, exploratory flag |
| Dataset shortcuts/artifacts | Grad-CAM audit; stated limitation |
| Population shift (two clinical sites) | No external validation (out of scope); explicit non-generalisation statement |
| Multiple comparisons | Pre-specified family; δ-rule; exploratory label |

---

# 4. Critical Technical Decisions

## 4.1 Master Configuration Reference

Every implementation parameter in one place; sources are TRD sections (not restated elsewhere in this document).

| Area | Parameter | Value | Source |
|---|---|---|---|
| Data | Task | 7-class, single-label, image-only | D2 |
| Data | Label order | akiec 0, bcc 1, bkl 2, df 3, mel 4, nv 5, vasc 6 | §4.2 |
| Split | Method / seed | Grouped stratified 7-fold; fold 0 test, 1 val, 2–6 train; seed 42, pre-declared fallback 43, 44… | D3, §5 |
| Split | Acceptance | Zero lesion overlap; class share per split in 11.8–16.8% | §5 |
| Preprocess | Resolution, resize | 224×224, full-image squeeze, Lanczos | D5 |
| Preprocess | Cache | Single uint8 array (≈1.51 GB) + index CSV + SHA-256 | §6 |
| Preprocess | Normalization | ImageNet mean/std, applied on GPU | D6 |
| Augmentation | Train only | H/V flip 0.5; rot90; RandomResizedCrop scale 0.8–1.0, ratio 0.95–1.05; brightness/contrast/saturation 0.15, hue 0 | D7 |
| Imbalance | Loss | Weighted CE, weights ∝ n^(−0.5), train counts, mean-normalised | D8 |
| Model | Architectures / weights | ResNet50, DenseNet121, EfficientNet-B0; torchvision V1 weights | D9, D10 |
| Model | Head | Dropout 0.3 → Linear(feature_dim, 7) | D11 |
| Adaptation | Strategies | FE / PFT / FFT, freeze maps per TRD §9.4 | D12 |
| Adaptation | BN | Frozen modules eval; trainable modules train | D13 |
| Optimiser | Type / wd | AdamW; 0.01, excluded for bias and norm | D14 |
| Optimiser | LR | FE head 1e-3; PFT, FFT backbone 1e-4, head 1e-3 | §10 |
| Schedule | Warm-up / decay | 1 epoch linear from 1%, cosine to 0, per iteration | D15 |
| Training | Epochs | FE 15; PFT 25; FFT 30; scratch 60 | §10 |
| Training | Early stopping | None; best-val checkpoint | D16 |
| Training | Batch | 64 train (drop_last), 128 inference; fallback 32 | D18 |
| Training | Precision | fp16 autocast + GradScaler; channels_last; grad-clip 1.0; no compile | D17 |
| Training | Selection | Val macro-F1; tie-break lower unweighted val CE | D19 |
| Loader | Workers | 2, persistent, pinned; seeded generator; GPU-side normalization | §10 |
| Sweep | Grid | FE head {3e-4, 1e-3, 3e-3}; PFT/FFT backbone {3e-5, 1e-4, 3e-4}; ties within 0.005 → smaller LR (A1 may refine) | §11 |
| Eval | Bootstrap | Lesion-level, B = 2,000, percentile 95%, paired | D23 |
| Reproducibility | Seeds | Split 42; training 42 (Tier 0), 43/44 (Tier 2) | D24 |
| Checkpoint | Cadence | `last.pt` each epoch, atomic; `best.pt` on improvement | §10.1 |

## 4.2 Dataset handling

**Specification:** TRD §4 (source, schema, integrity checks 1–6). **Practical reasoning added here:**
- *Why image-only* [D2]: HAM10000 metadata (age, sex, site) is informative but would turn the study into a multimodal one and add missing-value handling; the learning goal is image transfer.
- *Why avoid the 28×28 "MNIST" variants:* they discard the very detail transfer learning exploits at 224 px.
- *Why validate before splitting:* the splitter's guarantees depend on the one-class-per-lesion invariant and on duplicate handling; a failure here silently invalidates every downstream number.
- **Licence/ethics:** CC BY-NC 4.0 **[F, verify]**; attribute Tschandl et al. 2018; non-commercial, educational use; intended-use disclaimer on all outputs (PRD §9).

## 4.3 Lesion-level splitting

**Specification:** TRD §5. **Why this matters most:** with ≈1.34 images per lesion, random image-level splits place near-identical views on both sides of the split, rewarding memorisation **[L]**; E5 will quantify this locally.

| Decision point | Choice | Trade-off |
|---|---|---|
| Group key | `lesion_id` (merged with exact-duplicate groups if found) | No `patient_id` exists; residual patient-level leakage cannot be excluded |
| Stratification | Class label, approximate under grouping | Rare-class shares can drift; hence the 11.8–16.8% acceptance band |
| Seed selection | Pre-declared order, first to pass the band | Removes outcome-dependent split shopping |
| Single split vs CV | Single split (U4) | Cheap; ignores split variance; fold ids stored so 7-fold CV needs no redesign |

## 4.4 Preprocessing and augmentation

**Specification:** TRD §6–§7. **Practical reasoning:**
- *Cache at training resolution:* with ≈2 vCPUs (Colab free tier **[E]**), JPEG decoding would dominate; a uint8 array removes it. At 224 px the array is ≈1.5 GB, comfortable on both machines.
- *Squeeze rather than crop:* lesions are usually central, but cropping risks losing periphery that carries diagnostic border information; letterboxing wastes capacity on artificial borders. The 4:3→1:1 distortion is identical on every split.
- *Dihedral + mild crop + mild colour:* flips/rot90 are exact symmetries of dermoscopy; hue is untouched because colour is diagnostic.
- *Augmentation throughput is the main CPU risk* (R-02, U2): per-sample colour jitter on uint8 tensors is the most expensive op; the Phase-1 gate (loader ≥ 1.2× model throughput) decides whether to move augmentation to the GPU.

## 4.5 Class imbalance

**Specification:** TRD §8. **Practical reasoning:** inverse-sqrt weights (≈0.58 for `nv` to ≈4.4 for `df` **[E]**) are a middle path between no correction (minority classes under-learned) and full inverse frequency (≈58× spread, instability **[E]**). The exponent is principle-based, not evidence-based, hence U9: E4 will test it, and the matrix is **not** re-run unless E4 shows ≥ 0.02 val-macro-F1 advantage (TRD §20.2).

## 4.6 Hyper-parameters

**Specification:** §4.1 and TRD §10–§11. **Practical reasoning:**
- *AdamW at 1e-4 backbone / 1e-3 head* is a conventional fine-tuning regime **[E]**; the 3× sweep (3e-5…3e-4) brackets it by half a decade on each side.
- *Sweep applied equally to every strategy* so FE is not handicapped by receiving less tuning than fine-tuning (otherwise H1 is biased).
- *Single-seed sweeps* mean selection among near-ties is noise-driven (G6/A1).
- *Fixed epoch budgets* can be adjusted **once**, after the Tier-0 pilot, from validation curves only, then frozen (TRD §10).

## 4.7 Training configuration

**Specification:** §4.1 and TRD §10. **Additions:**
- **Batch-size fallback protocol (C6/D-protocol):** if a run runs out of memory at 64, rerun that single configuration at batch 32 with **unchanged LR**, no gradient accumulation, and a log entry noting that BN batch statistics and update count changed. Report that configuration with a footnote. Do not apply the fallback to other runs of the same architecture unless they also fail.
- **Mixed precision:** fp16 only (T4 lacks efficient bf16 **[F]**). Loss in fp32. Unscale before clipping.
- **Per-epoch cost control:** validate every epoch (≈2–4 s **[E]**); no test-set access during training.
- **Warm-up semantics:** warm-up counts iterations within epoch 1, so the LR trajectory is independent of resume point (store scheduler state).

## 4.8 Checkpointing, storage, and retention

**Specification:** TRD §10.1 (atomic `last.pt`, `best.pt`, auto-resume, config-hash guard).

**Storage budget (new gap G5, resolved by D31).** Drive free quota is **[E]** ≈15 GB, shared with anything else you store. Without a retention rule it can be exceeded:

| Artifact | Approx. size **[E, arithmetic]** | Count | Total |
|---|---|---|---|
| `best.pt` (fp32 weights): ResNet50 / DenseNet121 / EfficientNet-B0 / ConvNeXt-T | ≈94 / 28 / 16 / 111 MB | ≈15 runs per core architecture (E0, E1, E2, E6) + ≈8 extra ResNet50-sized (E3–E5, E7, E9) | ≈3 GB total |
| `last.pt` (weights + AdamW states ≈ 3× weights) | ≈280 / 85 / 48 MB | would be kept for every run | ≈6–9 GB if never deleted |
| Cache 224 px / 288 px | 1.5 / 2.5 GB | 1–2 | ≤ 4 GB |
| Raw archives | several GB | 1 | several GB |
| Logits, metrics, configs | < 1 MB per run | ≈60 | negligible |

**D31 — Retention policy:** delete `last.pt` automatically on successful completion (marker file written first); retain `best.pt`, `metrics.csv`, `config.yaml`, `env.json`, and logits for every run (test logits need `best.pt` after the freeze). Keep raw archives only if quota allows; otherwise keep checksums plus the cache and re-download if ever needed.

## 4.9 Reproducibility

**Specification:** TRD §15. **Practical emphasis:**
- Statistical, not bitwise, reproducibility is promised (NFR-01: ±0.02 macro-F1 on same seed/environment **[E]**).
- Deterministic mode is *warn-only*: some ops lack deterministic kernels. Record the warnings; if throughput drops materially, benchmark and document the cost rather than silently disabling determinism.
- Capture the **lineage chain** per run: data manifest hash → split hash → cache hash → config hash → commit → weight-file hash (D35).
- Acceptance: T-13 duplicate-run check, plus a fresh-Colab dry run of one FE run (NFR-02).

## 4.10 Computational constraints and session plan

| Constraint | Consequence | Plan |
|---|---|---|
| Colab session limits and disconnects **[E]** | Long runs may die | Per-epoch resume; queue skips completed runs; keep each run ≤ 30 min (NFR-03; see A3 for E3) |
| T4, ~16 GB VRAM | Batch 64 mostly feasible; DenseNet FFT borderline **[E]** | Fallback protocol §4.7 |
| ≈12–13 GB host RAM, ≈2 vCPUs **[E]** | Input pipeline, not GPU, may bottleneck | In-RAM uint8 cache; loader benchmark gate; U2 |
| Free-tier GPU quota not guaranteed | Schedule uncertainty | Tier ordering: finish Tier 0 (≈1.5–2.5 h **[E]**) first; each tier produces a reportable result |
| 16 GB laptop, no CUDA | No local training | CPU-only data prep, tests, analysis |

**Tier gating (U1):** after Phase 1 benchmark, recompute Tier totals from measured throughput; if measured time is more than 2× the estimate, drop Tier 2 first, then E1/E2 sweeps for DenseNet121, and say so in the report.

## 4.11 Decision dependency map

Dependencies that must be respected when scheduling work (resolves ordering ambiguities between sections):

| Upstream decision | Feeds | Consequence |
|---|---|---|
| U8 data access → cache (§4.2, TRD §6) | everything | Phase 0 blocker |
| Split (D3) → class weights (D8) | E0 onward | Weights computed from final train split only (T-05) |
| U2 loader benchmark → batch size, workers, augmentation location | all training | Resolve before E0 |
| E0 pilot curves → epoch-budget adjustment (once) | E1–E3 | Freeze budgets before sweeps |
| A1 seed pilot (if approved) → sweep tie margin | E1, E2 | Run before sweeps |
| E1/E2 → best validation config (C2) | E4, E5, E7, E9 | Ablations wait for sweeps |
| E4 → U9 decision | possible matrix rerun | Decide before freeze |
| U6 threshold recalibration → protocol freeze → test pass | E6 reporting, analysis | One-way gate |
| E6 seeds | Reporting only | Cannot influence selection (D32) |

---

# 5. Consistency Review: Conflicts, Gaps, Clarifications, and Amendments

Legend: **Clarification (C)** adds precision and changes no decision; adopted by this document. **Gap (G)**. **Amendment (A)** touches upstream text; **requires your approval** before it takes effect.

| ID | Type | Finding | Resolution | Status |
|---|---|---|---|---|
| G1 → **C1** | Gap | After sweeps, "the 9 core runs" is ambiguous (default-LR runs vs. selected configs) | Reported core matrix = the **selected** config per architecture × strategy (default LR if Tier 1 skipped). The freeze file lists these 9, E3, and any run in E4/E7/E9. Unselected sweep runs are never evaluated on test. | Adopted |
| G2 → **C2** | Gap | "Best validation config" (E4, E5, E7, E9) undefined | Best = highest val macro-F1 among the 9 selected configs; ties → fewer parameters. E5 uses that **architecture** with FFT at its selected LR (the demonstration needs an adaptable model even if FE or PFT is best). | Adopted |
| G3 → **C3** | Gap | How seeds enter reporting is unspecified | Headline = seed-42 run; E6 gives mean ± SD; no best-seed promotion (D32). | Adopted |
| G4 → **C4** | Gap | Which comparisons are "primary" is unspecified; multiplicity unaddressed | Pre-specified list P1–P10, unadjusted CIs, δ-rule, exploratory label (D33, D34). | Adopted |
| G5 → **D31** | Gap | Drive quota can be exceeded by retained `last.pt` files (§4.8) | Retention policy D31. | Adopted |
| **C5** | Clarification | Request asks for versions; TRD §17 asserts none | Compatibility floors + Phase-0 capture rule (§1.2). TRD stance preserved. | Adopted |
| **C6** | Clarification | TRD §10 gives batch-32 fallback without protocol | §4.7 fallback protocol (unchanged LR, log BN-batch change, footnote). | Adopted |
| **G6 → A1** | Gap | Sweep tie margin 0.005 is an unvalidated guess; seed variance is only measured in E6, *after* the freeze, so it cannot inform selection | **Proposed A1:** add a seed-variance pilot to Tier 0: EfficientNet-B0 FE and FFT, seeds 43 and 44 (4 runs, ≈ 30–45 min **[E]**), run before sweeps. Set the tie margin to max(0.005, observed SD of val macro-F1 across seeds). Amends TRD §11 and §12 (adds 4 Tier-0 runs). | **Needs approval** |
| **G7 → A2** | Gap | Melanoma-recall target can be met by over-predicting melanoma; PRD §11.1 has no precision companion | **Proposed A2:** report melanoma precision with recall and add it to the PRD §11.1 table using the one permitted pre-freeze recalibration (U6); suggested floors minimum 0.40, target 0.50, stretch 0.60 **[E, unverified]**. | **Needs approval** |
| **G8 → A3** | Conflict | PRD NFR-03 (each run ≤ 30 min) conflicts with TRD §18 estimate for E3 (≈25–40 min) | **Proposed A3:** exempt E3 from NFR-03 (limit 45 min; resumable), or alternatively cut E3 to 40 epochs; recommend exemption to preserve a like-for-like convergence budget. | **Needs approval** |
| G9 → **U11** | Gap/Open | ResNet50 PFT (`layer4`) trains ≈64% of backbone parameters **[E]**, so PFT ≈ FFT in capacity; H2 is weakly testable for ResNet50 | New open question U11 (§6). Default: keep as specified (D12); report trainable fraction; optional PFT-lite (final bottleneck only) as a Tier-2 add-on. | Open |
| G10 | Note | PRD §11.2 says "9 core runs … evaluated once on test"; consistent with C1 | No change | Closed |
| G11 | Note | E5 and the main test pass use different test sets | Stated explicitly in §3.5; no change | Closed |
| G12 | Note | Val macro-F1 is used for both checkpoint choice and LR choice, so val numbers are doubly optimistic | Val labelled "selection set"; never used for claims (§3.1) | Closed |

**Upstream consistency confirmed:** run counts (Tier 0+1 = 32), tier assignments, label order, split fractions, epoch budgets, LR grids, thresholds, and decision IDs D1–D30 match PRD/TRD. PRD FR-10 priority was already corrected to Must (Tier 0) to match TRD E3.

---

# 6. Updated Decision Register

## 6.1 New decisions introduced here (non-conflicting)

| ID | Decision | Rationale |
|---|---|---|
| D31 | Delete `last.pt` on completion; retain `best.pt`, logs, logits, configs | Keeps Drive within ≈15 GB **[E]** |
| D32 | Headline = seed-42 selected configs; no best-seed promotion | Prevents seed shopping |
| D33 | Practical-significance convention: "better" needs ΔCI ∌ 0 **and** \|Δ\| ≥ 0.02 macro-F1 | Aligns with same-seed repeatability tolerance (NFR-01) |
| D34 | Pre-specified comparison family P1–P10; others exploratory | Controls multiplicity informally |
| D35 | Cache torchvision weight files on Drive; record weight SHA-256 in `env.json` | Avoids repeated downloads; extends lineage |

These should be logged in TRD §24 at its next revision.

## 6.2 Open decisions (U1–U10 unchanged; U11 added)

| ID | Status | Notes added by this document |
|---|---|---|
| U1 Compute/time budget | Open | Tier-gating rule in §4.10 |
| U2 Loader vs GPU augmentation | Open | Gate: loader ≥ 1.2× model throughput; resolve before E0 (§4.11) |
| U3 Selection metric | Open | Keep val macro-F1; seed pilot (A1) will also reveal its noise level |
| U4 Variance protocol | Open | Seeds + (optional) 7-fold CV for final configs |
| U5 ConvNeXt-Tiny | Open | Rationale reframed as BN-free contrast (§2.2) |
| U6 Threshold recalibration | Open | A2 would use this window |
| U7 High-res value | Open | 288 default |
| U8 Dataset access path | Open | Phase-0 blocker |
| U9 Class-weight exponent | Open | E4; rerun trigger ≥ 0.02 |
| U10 ResNet50 V1 vs V2 | Open | E9 optional |
| **U11 PFT boundary for ResNet50** | **New, open** | Options: (a) keep `layer4` [default, matches TRD §9.4]; (b) PFT-lite = last bottleneck only; (c) report as-is with trainable fraction. Trade-off: (a) keeps one-boundary-per-architecture simplicity but blurs PFT/FFT for ResNet50; (b) sharper contrast but a second ResNet-specific rule and ≈1–2 extra runs. Resolve after E0 by comparing PFT and FFT results for ResNet50. |

## 6.3 Decisions requested from you
1. Approve or reject **A1** (seed-variance pilot), **A2** (melanoma precision companion), **A3** (E3 run-time exemption).
2. Confirm the **new decisions D31–D35** and the **clarifications C1–C6** for inclusion in the TRD change log.
3. Provide any schedule constraint for **U1** (deadline or available Colab hours) so tiers can be sized.
