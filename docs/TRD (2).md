# Technical Requirements Document (TRD)
## Transfer Learning for Medical Image Classification Using HAM10000

| Field | Value |
|---|---|
| Version | 1.0 (draft for approval) |
| Date | 2026-12-08 |
| Companion document | `PRD.md` (requirements, goals, success criteria) |
| Scope of this document | Technical decisions and specifications. Contains **no implementation code**. |
| Downstream documents | Implementation Plan, Test Plan, Tech Stack, CNN Architecture Selection, Evaluation Strategy, Critical Technical Decisions, Roadmap. These elaborate procedures but **must not contradict** decisions fixed here (change only via §24). |

### Evidence-quality legend (same as PRD)

| Tag | Meaning |
|---|---|
| **[F]** | Fact: established property of dataset/library/hardware, recalled from documentation, **not re-fetched during authoring**. Items gating a decision are in Appendix A. |
| **[L]** | Literature-supported; confirm exact citation before quoting. |
| **[E]** | Engineering estimate/assumption; unverified until measured. |
| **[D]** | Project decision with stated rationale. |

---

## 1. Purpose and Technical Scope

Specify how to build and evaluate a leakage-safe, reproducible transfer-learning study on HAM10000 (7-class, single-label, image-only), covering data pipeline, preprocessing, model adaptation strategies, training, evaluation, analysis, and reproducibility, within Google Colab T4 and a 16 GB CPU-only laptop.

**Design principles [D]:** (1) simplest approach that meets the learning and validity goals; (2) every component has a stated purpose; (3) identical protocol across compared configurations so differences are attributable; (4) validity before performance.

---

## 2. System Architecture

### 2.1 Logical components

```mermaid
flowchart LR
  A[Raw HAM10000<br/>zips + metadata CSV] --> B[Verify + validate<br/>checksums, counts, integrity]
  B --> C[Lesion-level split<br/>manifest CSV + SHA-256]
  B --> D[Preprocess + cache<br/>224x224 uint8 .npy]
  C --> E[Dataset + loaders<br/>aug on train only]
  D --> E
  E --> F[Model factory<br/>arch + strategy + freeze map]
  F --> G[Training engine<br/>AMP, AdamW, cosine, ckpt]
  G --> H[Run directory<br/>config, metrics, ckpts, logits]
  H --> I[Evaluation engine<br/>metrics + cluster bootstrap]
  H --> J[Analysis<br/>Grad-CAM, embeddings, errors]
  I --> K[Report tables + figures]
  J --> K
```

### 2.2 Component responsibilities

| Component | Responsibility | Inputs | Outputs |
|---|---|---|---|
| Data verifier | Provenance, checksums, integrity and schema assertions | Raw zips, metadata CSV | `data_manifest.json`, validation report |
| Splitter | Lesion-grouped, class-stratified partition with fold ids | Metadata CSV | `split_manifest.csv` (image_id, lesion_id, dx, label, fold, split) + hash |
| Cache builder | Fixed-resolution uint8 arrays | Raw images, manifest | `cache_{res}.npy`, `cache_{res}_index.csv`, checksum |
| Data module | Train/val/test datasets, augmentation, loaders | Cache, manifest | Batches (uint8 images, int labels) |
| Model factory | Build architecture, load weights, replace head, apply freeze map and BN policy | Config | Model + parameter groups |
| Training engine | Epoch loop, AMP, checkpointing, resume, logging | Model, loaders, config | Run directory |
| Evaluation engine | Metrics, CIs, paired comparisons, efficiency measures | Saved logits | Metric tables (CSV/JSON) |
| Analysis module | Grad-CAM, embeddings, error analysis | Checkpoints, logits | Figures, tables |
| Protocol gate | Freezes protocol; guards test access | Config hashes | `protocol_freeze.json`, `test_access_log.jsonl` |

---

## 3. Execution Environment and Topology

| Location | Role | Notes |
|---|---|---|
| Laptop (CPU-only, 16 GB) | Development, unit/integration tests (CPU), split generation, cache build (optional), analysis/plotting | Intel Arc iGPU **not used** **[D]**: PyTorch accelerator support there adds setup risk for no project benefit |
| Google Colab (T4) | All training and GPU inference | Verify the assigned GPU at session start and record it; only compare timings within the same GPU model **[E]** |
| GitHub repo | Source of truth for code, configs, docs | Colab clones a pinned commit; commit hash recorded per run |
| Google Drive | Persistent store: raw zips, cache, split manifest, run directories | Slow for many small files; therefore the cache is a **single array file** copied to Colab local disk each session **[D]** |

**Per-session routine [D]:** mount Drive → clone repo at pinned commit → install only missing extras (never upgrade the preinstalled PyTorch stack) → copy cache to local disk → verify SHA-256 → launch or resume a run. Cache is built **once** and verified by checksum thereafter.

---

## 4. Data Specification

### 4.1 Source and provenance
- Source: official HAM10000 release (Harvard Dataverse; Kaggle mirror as fallback) **[F, verify]**. Files: two image archives (part 1, part 2) and `HAM10000_metadata.csv`. Avoid the 28×28/64×64 "MNIST" derivative variants **[D]**.
- Record per file: SHA-256, byte size, source URL/DOI, retrieval date, licence (CC BY-NC 4.0 **[F, verify]**). Raw size is several GB **[E]**; raw archives live on Drive only.

### 4.2 Schema and label encoding
- Metadata columns **[F]**: `lesion_id`, `image_id`, `dx`, `dx_type`, `age`, `sex`, `localization`.
- **Label order [D]** (alphabetical, fixed forever): `akiec=0, bcc=1, bkl=2, df=3, mel=4, nv=5, vasc=6`. Stored in one constants module and in the manifest; any other ordering is a defect.
- **Model input is image-only [D].** Metadata is used solely for splitting (`lesion_id`) and post-hoc analysis (`dx_type`, `age`, `sex`, `localization`). Rationale: keeps the study on image transfer learning; avoids metadata-driven shortcuts; avoids missing-value handling (age has missing entries **[F]**).

### 4.3 Class distribution (expected; asserted in code at Phase 1)

| Class | Images | Approx. in train (≈71.4%) | Approx. in test (≈14.3%) |
|---|---:|---:|---:|
| nv | 6,705 | ~4,790 | ~960 |
| mel | 1,113 | ~795 | ~159 |
| bkl | 1,099 | ~785 | ~157 |
| bcc | 514 | ~367 | ~73 |
| akiec | 327 | ~233 | ~47 |
| vasc | 142 | ~101 | ~20 |
| df | 115 | ~82 | ~16 |

Approximate figures are **[E]** (arithmetic from proportions; actual splits are grouped so counts vary slightly).

### 4.4 Integrity checks (all must pass before any split is created)
1. Exactly 10,015 metadata rows and 10,015 readable image files; no missing/extra files.
2. Exactly 7 classes with the counts in §4.3; no unknown `dx` values.
3. All images decode as RGB; dimensions recorded; deviations from 600×450 reported (not silently resized).
4. Each `lesion_id` maps to exactly one `dx`.
5. Exact-duplicate detection via content hash across the dataset; duplicates across different `lesion_id`s are reported and, if present, merged into one group for splitting **[D]**.
6. Unique-lesion count reported (expected ≈7,470 **[F]**).

---

## 5. Data Splitting

**Method [D]:** lesion-grouped, class-stratified, derived from a 7-fold partition.

1. Run grouped stratified K-fold (K=7, shuffled, fixed seed) over images, grouping by `lesion_id` (or merged duplicate groups) and stratifying by `label`.
2. Assign **fold 0 → test, fold 1 → val, folds 2–6 → train**. Resulting target ratio ≈ 71.4 / 14.3 / 14.3 (images ≈ 7,150 / 1,430 / 1,430 **[E]**).
3. Persist `split_manifest.csv` (including the 7-fold id, so rotating folds for cross-validation requires no new design). Record SHA-256.

**Why 7-fold-derived and not an arbitrary 70/15/15:** it yields a nearly exact 70/15/15 split with a principled, class-stratified, group-safe algorithm, and gives a ready-made cross-validation structure for U4 at no extra design cost.

**Seed policy [D]:** split seed = 42. Acceptance criteria after splitting: (a) zero `lesion_id` overlap between any split pair (hard assert); (b) every class's share in val and test within **11.8–16.8%** (≈14.29% ± 2.5 pp). If criterion (b) fails, try seeds 43, 44, … **in that pre-declared order** and log every attempt; the first passing seed is used. This removes any freedom to pick a split by looking at model outcomes.

**Validity limitations (documented, not solved) [F]:** no patient identifier exists, so different lesions from the same patient may span splits; near-duplicate images across different lesion IDs may exist beyond exact duplicates.

**Leaky demonstration split [D]:** an independent image-level random stratified split (same ratios, seed 42) stored as `split_leaky_demo.csv`. It is used only by experiment E5, never for model selection or any reported "valid" metric.

**Evaluation unit [D]:** the image is the primary prediction unit. Because several test images share a lesion, uncertainty is estimated by lesion-level resampling (§13.3). Lesion-level probability averaging is an optional Tier-2 report.

---

## 6. Preprocessing and Caching

| Step | Specification | Rationale |
|---|---|---|
| Color space | RGB, 8-bit | Native format |
| Spatial resize | Resize full image (no crop) to **224×224**, accepting a 4:3 → 1:1 aspect squeeze; PIL Lanczos resampling **[D]** | 224 is the native resolution of all four candidate backbones **[F]**. Cropping risks removing lesion periphery; letterboxing wastes pixels and adds artificial borders. Squeeze is mild, applied identically to all splits, and the CNNs adapt during fine-tuning. Keeps pipeline simple. |
| Storage | One `uint8` array, shape (N,224,224,3), plus row-index CSV; ≈1.51 GB for 10,015 images **[E, arithmetic]** | Fits Colab RAM and laptop RAM; one-file Drive copy is fast; eliminates JPEG decoding at training time (critical with ~2 vCPUs) |
| Normalization | ImageNet mean/std (0.485, 0.456, 0.406 / 0.229, 0.224, 0.225), applied on GPU after batch transfer **[D]** | Pretrained weights expect it **[F]**; dataset-specific statistics offer no benefit here and would be one more fitted quantity to leak-proof |
| Dataset-wide statistics | None computed from data | No preprocessing parameter is learned from val/test (NFR-05) |
| Hair/artifact removal, color constancy, segmentation | **Not used** **[D]** | Adds sophistication without a stated learning goal; removing artifacts would also hide the shortcut risk we want to study (§14) |
| Resolution flexibility | Cache builder parameterised by resolution; a second cache (default 288×288, ≈2.49 GB **[E]**) supports ablation E7 (U7) | Keeps the resolution ablation cheap |

The cache is deterministic: same raw files + same resize settings ⇒ same SHA-256. The hash is stored in every run's `env.json`.

---

## 7. Augmentation

Train-time only; validation/test receive no augmentation.

| Augmentation | Parameters | Rationale |
|---|---|---|
| Random horizontal flip | p=0.5 | Dermoscopy has no canonical orientation |
| Random vertical flip | p=0.5 | Same |
| Random 90° rotation | uniform over {0°,90°,180°,270°} | Completes the artifact-free dihedral group; avoids interpolation corners |
| Random resized crop | scale 0.80–1.00, aspect ratio 0.95–1.05, output 224×224 | Scale/translation invariance; mild so lesion rarely cut off |
| Color jitter | brightness 0.15, contrast 0.15, saturation 0.15, **hue 0** | Camera/lighting variation; color is diagnostically relevant, so hue is untouched |

**Deliberately excluded [D]:** arbitrary-angle rotation (black-corner artifacts), heavy elastic/GAN synthesis, CutMix/mixup, random erasing, Gaussian blur (would complicate interpretation of results; revisit only if overfitting is severe and documented).

**Same augmentation recipe for all architectures and strategies [D]**, so that augmentation is not a confounder. Throughput of this pipeline on 2 vCPUs is a known risk (R-02); see U2.

---

## 8. Class Imbalance Handling

**Primary method [D]: class-weighted cross-entropy with inverse-square-root frequency weights**, computed from **training-split counts only**.

- Raw weight: `n_c^(-0.5)`, normalised so the training-distribution-expected weight equals 1 (keeps the loss scale comparable to unweighted CE).
- Illustrative weights **[E]**: nv ≈ 0.58, mel ≈ 1.42, bkl ≈ 1.43, bcc ≈ 2.09, akiec ≈ 2.62, vasc ≈ 3.98, df ≈ 4.41 (max/min ≈ 7.6×).

| Option | Decision | Rationale |
|---|---|---|
| Unweighted CE | Ablation (E4) | Reveals what weighting actually buys |
| Inverse-frequency (exponent 1.0) | Ablation (E4) | Max/min ratio ≈ 58×; commonly destabilises training with tiny classes **[E]** |
| **Inverse-sqrt (exponent 0.5)** | **Primary** | Compromise: lifts minority gradients without making ~80 images dominate |
| Weighted random sampler / oversampling | Ablation (E4) | Repeats few images many times → memorisation risk with 82-image classes **[E]** |
| Focal loss, LDAM, logit adjustment | Out of scope | Added complexity; revisit as future work |

Decision-time adjustments (threshold tuning for melanoma recall) are **not** applied in the primary results; operating-point analysis may be shown as exploratory analysis using validation data only. Exponent choice is provisional pending E4 (U9).

---

## 9. Model Specification

### 9.1 Architecture candidates

| | ResNet50 | DenseNet121 | EfficientNet-B0 | ConvNeXt-Tiny (gated, U5) |
|---|---|---|---|---|
| Core idea | Residual bottlenecks | Dense concatenative connectivity | Compound-scaled MBConv + squeeze-excite | Modernised ConvNet: 7×7 depthwise, LayerNorm, GELU |
| Parameters (ImageNet head) **[F]** | ≈25.6 M | ≈8.0 M | ≈5.3 M | ≈28.6 M |
| Backbone params with 7-class head **[E, arithmetic]** | ≈23.5 M | ≈7.0 M | ≈4.0 M | ≈27.8 M |
| Pooled feature dim **[F]** | 2048 | 1024 | 1280 | 768 |
| Normalization layers | BatchNorm | BatchNorm | BatchNorm | LayerNorm |
| Torchvision ImageNet-1k top-1 (V1 recipe) **[F, verify]** | 76.13% | 74.43% | 77.69% | 82.52% |
| Role | Canonical baseline | Medical-imaging staple; parameter-efficient | Efficiency/accuracy frontier | Strong modern backbone; BN-free contrast |
| Tier | 0 | 0 | 0 | 2 |

**Why these three (and not more) [D]:** they cover residual, dense, and compound-scaled designs spanning ≈4–24 M parameters, all run comfortably on a T4 with batch 64 under fp16 **[E]**, and all ship in torchvision with weights. A fourth architecture adds little additional insight per GPU-hour. **Excluded:** VGG16/19 (≈138 M parameters dominated by FC layers; poor value), InceptionV3 (299×299 convention complicates uniform protocol), MobileNetV2/V3 (redundant with EfficientNet), Vision Transformers (outside "CNN" scope). Full comparative justification belongs to the CNN Architecture Selection document and must be consistent with this table.

### 9.2 Weights
- **Torchvision ImageNet-1k weights**, using the V1/standard-recipe checkpoint for every architecture **[D]**. DenseNet121, EfficientNet-B0, and ConvNeXt-Tiny ship only that recipe **[F, verify]**; using V1 for ResNet50 keeps the pretraining recipe uniform across architectures.
- ResNet50 V2 weights (≈80.9% top-1 **[F, verify]**) are trained with a heavier recipe (label smoothing, mixup, etc.); recipes of that kind have been reported to yield *less* transferable penultimate features **[L, verify: Kornblith et al. 2021]**. Tested as optional E9 (U10).

### 9.3 Head replacement [D]
Replace the final ImageNet classifier with **Dropout(p=0.3) → Linear(feature_dim, 7)** for every architecture (EfficientNet's native 0.2 dropout is replaced by the uniform 0.3 so heads are comparable; ConvNeXt retains its LayerNorm+Flatten and replaces only the final linear layer). Linear-layer initialisation: framework default. A single linear layer keeps FE a true "linear probe", making FE vs. fine-tuning a clean contrast.

### 9.4 Adaptation strategies and freeze maps

| Strategy | Trainable | Frozen |
|---|---|---|
| **FE** (feature extraction) | New head only | Entire backbone |
| **PFT** (partial fine-tuning) | New head + the last stage(s) below | Everything earlier |
| **FFT** (full fine-tuning) | All parameters | Nothing |

| Architecture | PFT unfreezes (torchvision module names **[F, verify]**) |
|---|---|
| ResNet50 | `layer4` (+ head). Note: layer4 holds ≈15 M of ≈23.5 M backbone parameters **[E]** — "last stage" ≠ "small fraction of parameters" |
| DenseNet121 | `features.denseblock4` + `features.norm5` (+ head) |
| EfficientNet-B0 | `features[6]`, `features[7]`, `features[8]` (final MBConv stages and 1×1 conv) (+ head) |
| ConvNeXt-Tiny | `features[6]` (downsample), `features[7]` (stage 4) (+ head) |

The trainable-parameter fraction differs across architectures under PFT; it is **logged and reported as a covariate**, and the freeze-map unit test asserts the exact trainable set.

**Rationale for the PFT definition [D]:** the principal transfer-learning hypothesis is that early layers learn generic features (edges, textures) and late layers task-specific ones **[L]**; PFT tests it with one clear, reproducible boundary per architecture. Gradual unfreezing and layer-wise LR decay are **excluded** as unneeded complexity.

### 9.5 BatchNorm policy [D]
- **Frozen modules' BN layers are kept in eval mode** (use ImageNet running statistics; no stat updates), re-applied after every switch to training mode.
- **Trainable modules' BN layers run in train mode** (batch statistics, running stats updated). Batch size 64 with `drop_last` for the training loader keeps batch statistics reliable.
- Rationale: letting frozen BN layers update statistics on a skewed, small domain while their affine parameters are frozen silently changes the "frozen" features and confounds FE. Verified by a unit test (§19, T-07).
- ConvNeXt (LayerNorm) is unaffected; stochastic-depth settings stay at torchvision defaults for all architectures (active only in trainable, train-mode blocks).

---

## 10. Training Specification

| Item | Specification | Rationale |
|---|---|---|
| Loop | Explicit custom PyTorch loop **[D]** | Learning objective LO-7; transparent BN/AMP/freeze behaviour; Lightning/Trainer abstractions hide exactly what we study |
| Loss | Weighted CE (§8), computed in fp32 | Numerical safety under AMP |
| Optimizer | AdamW | Robust default for fine-tuning; decoupled weight decay |
| Parameter groups | `head` (new layer) and `backbone_trainable` (PFT/FFT) with separate LRs | Discriminative LR: new head needs larger LR than pretrained weights **[L]** |
| Weight decay | 0.01, **excluded** for biases and normalization parameters | Standard practice |
| Default LRs (Tier 0) | FE: head 1e-3. PFT/FFT: backbone 1e-4, head 1e-3 | Conventional AdamW fine-tuning ranges **[E]**; bounded sweep in §11 |
| Schedule | Per-iteration linear warm-up over epoch 1 (from 1% of peak), then cosine decay to 0 | Stabilises early fine-tuning; no extra hyper-parameters to tune |
| Epoch budgets | FE: 15; PFT: 25; FFT: 30; random-init baseline: 60 **[E]** | Chosen from typical convergence behaviour; may be adjusted once **after the Tier-0 pilot using validation learning curves only**, then frozen |
| Early stopping | **None.** Fixed budgets with cosine schedule; best-validation checkpoint retained **[D]** | Cosine assumes a fixed horizon; early stopping interacts badly with it and adds a patience hyper-parameter |
| Batch size | 64 train (drop_last); 128 for inference; fallback 32 if VRAM-bound (DenseNet121 FFT is the likeliest) **[E]** | Reliable BN statistics; fits T4 under AMP |
| Precision | fp16 autocast + GradScaler; `channels_last` memory format **[D]** | T4 has fp16 tensor cores; no efficient bf16 **[F]**. `torch.compile` not used (compile time/benefit uncertain on Colab) |
| Gradient clipping | Global norm 1.0 (after unscaling) | Guards against AMP/fine-tuning spikes |
| Regularisation | Head dropout 0.3, weight decay, augmentation; no label smoothing | Label smoothing alters probability calibration and confounds later analysis |
| Selection metric | Validation macro-F1 each epoch; tie-break lower validation (unweighted) CE | Aligned with the primary evaluation metric (U3 notes noise) |
| Retraining on train+val | **Not done** **[D]** | Keeps one frozen protocol and a clean val/test story; small cost in training data |
| Data loading | Batch size 64; 2 worker processes, persistent, pinned memory; train loader shuffled with a seeded generator; uint8 batches transferred to GPU, normalised there | Minimises CPU work on a ~2-vCPU host |

### 10.1 Checkpointing and resume [D]
- `last.pt` written every epoch **atomically** (temp file → rename) to Drive: model, optimizer, scheduler, GradScaler, epoch, best metric, Python/NumPy/PyTorch/CUDA RNG states, loader-generator state.
- `best.pt` written whenever the selection metric improves.
- On startup, a run directory with `last.pt` is resumed automatically; completed runs (marker file) are skipped. Expected loss from a disconnect ≤ 1 epoch (NFR-04).
- A pre-flight "stale-run" check prevents resuming with a changed config (config hash mismatch → abort).

### 10.2 Per-epoch logging
Train loss (weighted and unweighted), val loss (weighted and unweighted), val macro-F1, val balanced accuracy, learning rates per group, epoch wall time, peak GPU memory. Format: CSV per run (+ optional TensorBoard).

---

## 11. Hyper-parameter Search Space (Bounded)

Search is deliberately small (**[D]**: learning-from-the-method over leaderboard-chasing). All selection uses validation macro-F1; ties within 0.005 resolve to the **smaller** LR (more conservative).

| Strategy | Swept | Grid | Fixed |
|---|---|---|---|
| FE | head LR | {3e-4, **1e-3**, 3e-3} | wd 0.01, batch 64 |
| PFT | backbone LR | {3e-5, **1e-4**, 3e-4} | head LR 1e-3 |
| FFT | backbone LR | {3e-5, **1e-4**, 3e-4} | head LR 1e-3 |

Bold = Tier-0 default. Per architecture × strategy the sweep costs 2 extra runs (default already run), applied **equally to every strategy** so FE is not disadvantaged by receiving less tuning than fine-tuning. Everything else (augmentation, loss, batch, epochs) is held fixed; no search over optimiser type, dropout, or weight decay.

---

## 12. Experiment Matrix and Tiers

Run naming: `{arch}-{strategy}-lr{value}-s{seed}`, e.g., `resnet50-fft-lr1e-4-s42`. Split seed fixed at 42; training seed 42 unless stated.

| ID | Experiment | Runs | Tier | Notes |
|---|---|---:|---|---|
| E0 | Core matrix: 3 arch × {FE,PFT,FFT}, default HPs, seed 42 | 9 | 0 | Majority-class baseline computed analytically (no training) |
| E3 | Random-init baseline: ResNet50, all layers trainable, 60 epochs, LR 1e-3 | 1 | 0 | Quantifies transfer benefit (G4, H5) |
| E1 | FE head-LR sweep | 6 | 1 | Extra 2 LRs × 3 arch |
| E2 | PFT/FFT backbone-LR sweep | 12 | 1 | Extra 2 LRs × 2 strategies × 3 arch |
| E4 | Imbalance ablation on best validation config: unweighted CE; inverse-frequency (exp. 1.0); weighted sampler + unweighted CE | 3 | 1 | Main matrix keeps exponent 0.5 unless U9 amended |
| E5 | Leaky-split demonstration: best-config arch, FFT, leaky split | 1 | 1 | Quantify inflation (H4); never used for selection |
| E6 | Seeds 43, 44 for each of the 9 tuned configs | 18 | 2 | Seed variance; mean ± SD alongside bootstrap CI |
| E7 | Higher-resolution (default 288×288) on best config | 1–2 | 2 | U7 |
| E8 | ConvNeXt-Tiny: FE, PFT, FFT | 3 (+sweeps if budget) | 2 | Gated by U5 |
| E9 | ResNet50 V2-weights check (FFT) | 1 | 2 | U10 |
| E10 | Probability-averaging ensemble; calibration (ECE, temperature scaling fit on val) | 0 (post-hoc) | 2 | From saved logits |

Dependencies: E0 → (E1, E2, E3) → protocol freeze → E4/E5/E7/E9 (use best validation config) → E6 → final test pass. **Protocol freeze** occurs before any test evaluation (§13.4); after the freeze, no hyper-parameter or protocol change is permitted without an amendment.

---

## 13. Evaluation Implementation

### 13.1 Metrics (computed from saved logits; image-level)

| Metric | Role | Definition notes |
|---|---|---|
| **Macro-F1** | **Primary** | Mean of 7 per-class F1; zero-division → 0 |
| Balanced accuracy | Secondary | Macro-averaged recall |
| Per-class precision/recall/F1 | Diagnostic | With support counts |
| **Melanoma recall (sensitivity) and specificity** | Safety-critical class | One-vs-rest; precision also shown, to expose the sensitivity/precision trade-off |
| Macro AUROC (OvR), macro PR-AUC (average precision) | Threshold-free quality | PR-AUC is informative under imbalance |
| MCC (multi-class) | Single-number robustness check | |
| Accuracy | Context only | Majority baseline = 66.95% |
| Log-loss (NLL) | Probabilistic quality | |
| Confusion matrices | Raw and row-normalised | |
| ECE, reliability diagram | Tier 2 | 15 bins; temperature fitted on **val** only |

### 13.2 Efficiency measures
Total and trainable parameters; mean epoch time; inference throughput (images/s at batch 128, fp16, after 3 warm-up batches, mean of 20 timed batches); peak GPU memory (`max_memory_allocated`). Measured on the same GPU model; GPU name recorded.

### 13.3 Uncertainty and comparison
- **Lesion-level cluster bootstrap [D]**: resample `lesion_id` groups with replacement from the test set, B = 2,000, percentile 95% CIs for every headline metric. A resample lacking a class is NaN-aware and counted (expected to be vanishingly rare with ~1,000 lesions **[E]**).
- **Paired bootstrap for model comparison [D]**: apply identical resampled lesion sets to two models' predictions and report the ΔCI of macro-F1 (and melanoma recall).
- **Decision rule:** a configuration is "better" only if the ΔCI excludes 0. Otherwise the pair is reported as indistinguishable and the cheaper option (fewer parameters / less compute) is noted as preferable.
- Tier 2 adds seed mean ± SD (3 seeds) as a second variance source, explicitly noting that seeds on one fixed split do **not** capture split-to-split variance (U4).
- Per-class CIs for df/vasc will be wide (≈16–20 test images **[E]**); the report must say so rather than rank on them.

### 13.4 Test-set discipline [D]
1. During development, only train and val are loaded by training/selection code.
2. `protocol_freeze` step writes `protocol_freeze.json` (config hashes, split hash, cache hash, commit, list of runs to evaluate, date).
3. The test-evaluation script **refuses to run** unless that file exists, and appends every invocation to `test_access_log.jsonl`.
4. All frozen runs are evaluated on test in one pass. Any later change is an amendment, labelled post-hoc.
5. Provisional success thresholds (PRD §11.1) may be recalibrated once before step 2 only.

### 13.5 Sanity baselines
Majority-class classifier (analytical); label-shuffle control (train on permuted training labels → must score near chance on val; otherwise a pipeline leak/bug exists); overfit-one-batch test.

---

## 14. Interpretability and Analysis

| Analysis | Specification | Tier | Caveat |
|---|---|---|---|
| Grad-CAM | Per architecture, best FFT model (plus FE contrast for one architecture). Target layers: ResNet50 `layer4[-1]`; DenseNet121 `features` final output; EfficientNet-B0 `features[-1]`; ConvNeXt `features[-1]` **[F, verify]**. Panels: 4 highest-confidence correct and 4 misclassified test images per class (fixed seed). | 1 | Saliency maps are qualitative and can mislead **[L]**; used to look for border/ruler/vignette reliance |
| Embedding analysis | Penultimate (post-pooling) features on the val set: ImageNet-pretrained (= FE embedding, since FE leaves the backbone untouched) vs. fine-tuned; 2-D t-SNE (PCA init, perplexity 30, fixed seed) **plus numeric companions**: 5-NN accuracy and silhouette score on class labels | 1 | t-SNE geometry is not quantitatively reliable **[L]**; numeric companions supply measurable evidence for LO-1 |
| Error analysis | Dominant confusion pairs (expect mel↔nv, bkl↔nv, bcc↔akiec **[E]**); melanoma false negatives by `dx_type`, localization, age band | 1 | Subgroup counts small → descriptive only |
| Shortcut probing | Grad-CAM inspection plus optional comparison of accuracy on centre-cropped vs. full images | 2 | Qualitative evidence only; limitation stated, not claimed solved |
| Ensemble, calibration | See E10 | 2 | |

Grad-CAM implementation: library vs. manual hooks is a low-stakes choice; default is the `pytorch-grad-cam` package (supports all four architectures), manual hooks as fallback if version conflicts occur.

---

## 15. Reproducibility Specification

| Mechanism | Specification |
|---|---|
| Seeding | One seed sets Python, NumPy, PyTorch (CPU+CUDA); DataLoader generator and `worker_init_fn` seeded per worker |
| Determinism flags | `cudnn.benchmark` off; `cudnn.deterministic` on; deterministic-algorithms mode in **warn-only** mode with `CUBLAS_WORKSPACE_CONFIG` set; list of warned ops stored in `env.json` |
| Expectation | Statistical, not bitwise, reproducibility: same seed/environment ⇒ macro-F1 within ±0.02 (NFR-01 **[E]**); cross-GPU-type bitwise equality is **not** promised **[F]** |
| Environment capture | `env.json`: Python/PyTorch/torchvision/CUDA/cuDNN versions, `pip freeze`, GPU name, host RAM/vCPU count, git commit (and dirty flag), config hash, split hash, cache hash, determinism warnings |
| Configs | Hierarchical YAML (base → model → strategy → experiment); fully resolved config written to the run directory; hyper-parameters never hard-coded |
| Artifacts per run | `config.yaml`, `env.json`, `metrics.csv`, `last.pt`, `best.pt`, `val_logits.npz`, `test_logits.npz` (test only after freeze; contains image_id, lesion_id, y_true, float32 logits), completion marker |
| Data lineage | `data_manifest.json` → `split_manifest.csv` (hash) → cache (hash) → run; all hashes recorded |
| Traceability | Report table mapping every reported number to its run directory |
| Environment pinning | Do **not** upgrade the Colab-preinstalled PyTorch stack; pin extras; local venv mirrors Colab's major versions (CPU build) |

---

## 16. Repository and Module Specification

```
ham10000-tl/
├── configs/            # base.yaml, models/, strategies/, experiments/
├── src/htl/
│   ├── data/           # metadata, validation, splitting, cache, datasets, transforms
│   ├── models/         # factory, heads, freeze maps, BN policy
│   ├── train/          # engine, checkpointing, schedulers, logging
│   ├── eval/           # metrics, bootstrap, comparison, efficiency, protocol gate
│   ├── analysis/       # gradcam, embeddings, error analysis, plotting
│   └── utils/          # seeding, hashing, env capture, constants (label order)
├── scripts/            # numbered CLI entry points (download/verify → split → cache → train → freeze → evaluate → analyse)
├── notebooks/          # thin Colab driver (mount, clone, copy cache, call scripts)
├── tests/              # unit + integration (CPU-runnable)
├── docs/               # the nine Markdown documents
└── runs/               # git-ignored; synced to Drive
```

Rules **[D]**: logic lives in `src/`, never in notebooks; every script is config-driven and idempotent; the label order lives in exactly one place; test-set loading is available only through the protocol-gated evaluation path.

---

## 17. Technology Stack (summary; the Tech Stack document elaborates)

| Layer | Choice | Justification | Rejected |
|---|---|---|---|
| Language/runtime | Python (match Colab's version) | Ecosystem; zero setup on Colab | n/a |
| Deep learning | **PyTorch + torchvision** (Colab-preinstalled) | Weights for all candidate models in one package; transparent loops; no extra dependency | TensorFlow/Keras (second ecosystem, no benefit), fastai (hides mechanics) |
| Pretrained-model source | torchvision | Sufficient for 4 architectures | `timm` (extra dependency; adopt only if a Tier-2 need arises) |
| Data/ML utilities | NumPy, pandas, scikit-learn (grouped stratified K-fold, metrics, t-SNE), Pillow | Standard, CPU-friendly, open-source | torchmetrics (redundant with scikit-learn) |
| Augmentation | `torchvision.transforms.v2` | No extra dependency; works on uint8 tensors | Albumentations (extra dependency, also CPU-bound); Kornia (reserved as GPU-augmentation fallback, U2) |
| Config | PyYAML + plain dataclass-style config objects | Minimal, inspectable | Hydra (steeper learning curve, little benefit at this scale) |
| Tracking | CSV/JSON per run (+ optional TensorBoard) | Free, offline, survives Colab resets via Drive | W&B/MLflow (accounts/infrastructure overhead) |
| Visualisation | matplotlib; `pytorch-grad-cam` (optional) | Open-source, scriptable | Interactive dashboards (out of scope) |
| Testing/quality | pytest; ruff (optional) | Runs on laptop CPU | CI services (not needed) |
| Source control/persistence | Git + GitHub; Google Drive | Free; versioned code, durable artifacts | Local-only storage (lost on Colab reset) |
| Assistant | Codex (limited access) | Boilerplate and test drafts only; everything reviewed | Dependence on it for design decisions |

Exact versions are pinned in Phase 0 from the actual Colab runtime and recorded; this TRD asserts no version numbers **[D]**, as they cannot be verified from here.

---

## 18. Performance and Resource Budget

All numbers are **[E]** until measured in the Phase-1 benchmark; if measured values are >2× worse, tiers are re-scoped (U1).

| Quantity | Estimate | Basis |
|---|---|---|
| Training throughput (T4, AMP, 224 px, batch 64) | ResNet50 ≈ 200–350 img/s; DenseNet121 ≈ 150–250; EfficientNet-B0 ≈ 250–450 | Typical T4 behaviour |
| FFT epoch time (~7,150 train images) | ≈ 20–50 s, plus ≈ 2–4 s validation | Throughput above |
| Run time | FE ≈ 2–6 min; PFT ≈ 6–12 min; FFT ≈ 10–20 min; random init (60 epochs) ≈ 25–40 min | Epoch budgets in §10 |
| Tier totals | Tier 0 ≈ 1.5–2.5 h; Tier 1 ≈ +4–6 h; Tier 2 ≈ +6–8 h | Sum over §12 |
| VRAM | ResNet50/EfficientNet-B0 ≲ 8 GB; DenseNet121 FFT possibly 8–11 GB at batch 64 | Fallback batch 32 |
| Host RAM | Cache ≈ 1.5 GB + workers; peak ≲ 6 GB | Well within ~12 GB |
| Cache build | ≈ 2–5 min single-core CPU | ~10 k JPEG decodes + resizes |

**Input-pipeline benchmark (Phase 1) [D]:** measure loader-only throughput (images/s) with the full augmentation recipe at 2 workers. Gate: loader throughput ≥ 1.2× the fastest model's training throughput (otherwise U2 → GPU augmentation).

---

## 19. Testing Considerations (detailed cases belong to the Test Plan)

| ID | Level | Check | Pass criterion |
|---|---|---|---|
| T-01 | Data validation | Counts, classes, readability, one-class-per-lesion, duplicate hashes (§4.4) | All assertions pass |
| T-02 | Unit | Splitter: zero lesion overlap; class share tolerance; determinism under fixed seed | Hard asserts; identical manifest hash on re-run |
| T-03 | Unit | Label mapping round-trip and single-source constant | Order matches §4.2 |
| T-04 | Unit | Transform shapes/dtypes/ranges; eval transform has no randomness | Deterministic eval output |
| T-05 | Unit | Class weights computed from train split only; normalisation property | Expected-weight = 1 within 1e-6 |
| T-06 | Unit | Freeze maps: exact trainable-parameter set per architecture × strategy | Matches §9.4 |
| T-07 | Unit | BN policy: frozen modules' BN in eval after `train()`; running stats unchanged after a FE step | Running stats identical before/after |
| T-08 | Unit | Metrics vs. scikit-learn on toy cases; bootstrap reproducibility with fixed seed | Equality within tolerance |
| T-09 | Integration | Checkpoint round-trip + resume equals uninterrupted run (tiny config, CPU) | Metrics equal within tolerance |
| T-10 | Integration | End-to-end smoke: 2 epochs on 256 images, produce logits and metrics | Artifacts present |
| T-11 | Model validation | Overfit-one-batch (64 images) | Train loss → near 0 |
| T-12 | Model validation | Label-shuffle control | Val macro-F1 ≈ chance; far below real runs |
| T-13 | Experimental | Duplicate-run determinism (same seed, same GPU) | ΔmacroF1 ≤ 0.02 |
| T-14 | Experimental | Test-access guard refuses without freeze file; log appended on use | Behaviour verified |
| T-15 | Experimental | Throughput/VRAM benchmark per architecture | Within §18 gates |

---

## 20. Decision Register

### 20.1 Resolved decisions

| ID | Decision | Rationale | Alternatives rejected | Tag |
|---|---|---|---|---|
| D1 | PyTorch + torchvision | One package supplies models/weights/transforms; transparent loops | TF/Keras, fastai | [D] |
| D2 | 7-class single-label, image-only input | Focus on image transfer learning; no metadata shortcuts | Metadata fusion | [D] |
| D3 | Lesion-grouped, stratified split from 7-fold partition (fold 0 test, 1 val, 2–6 train), seed 42 with pre-declared fallback seeds | Prevents leakage; principled stratification; reusable for CV | Random image-level split (leaks) | [D] |
| D4 | Image-level evaluation with lesion-level resampling for CIs | Matches model output; handles within-lesion correlation | Treating images as independent | [D] |
| D5 | 224×224 full-image squeeze resize, cached as uint8 | Native backbone size; zero decode cost; simple | Center crop, letterbox, higher res as default | [D] |
| D6 | ImageNet normalization | Required by pretrained weights | Dataset statistics | [D] |
| D7 | Dihedral flips/rot90, mild random-resized-crop, brightness/contrast/saturation jitter | Valid invariances; cheap on CPU | Arbitrary rotation, hue jitter, mixup | [D] |
| D8 | Weighted CE, exponent 0.5, train-split counts | Balances minority gradient vs. stability | Inverse-frequency, sampler, focal (ablated or deferred) | [D] |
| D9 | Three core architectures: ResNet50, DenseNet121, EfficientNet-B0 | Distinct design families; tractable; all available | VGG, Inception, MobileNet, ViT | [D] |
| D10 | Torchvision V1-recipe weights for all | Uniform pretraining recipe | ResNet50 V2 (tested as E9) | [D] |
| D11 | Head = Dropout 0.3 + Linear(→7) | Uniform across architectures; clean linear probe | MLP heads | [D] |
| D12 | Three strategies (FE, PFT, FFT) with fixed freeze maps | Clear contrast, one boundary per architecture | Gradual unfreezing, layer-wise LR decay | [D] |
| D13 | Frozen BN eval; trainable BN train | Keeps FE truly frozen; sound statistics for adapted layers | All-BN-train; all-BN-frozen | [D] |
| D14 | AdamW, two param groups, wd 0.01 excluding bias/norm | Standard, simple discriminative LR | SGD+momentum (more tuning), Lion | [D] |
| D15 | 1-epoch warm-up + cosine per iteration | Stability, no extra tuning | Step/plateau schedules | [D] |
| D16 | Fixed epoch budgets, no early stopping, best-val checkpoint | Compatible with cosine | Patience-based stopping | [D] |
| D17 | fp16 AMP, channels_last, grad-clip 1.0, no `torch.compile` | T4-suitable and stable | bf16, fp32, compile | [D] |
| D18 | Batch 64 (fallback 32) | BN stability; fits T4 | Very small batches | [D] |
| D19 | Checkpoint selection on val macro-F1, tie-break val CE | Aligned with primary metric | Val accuracy (imbalance-blind) | [D] |
| D20 | No retraining on train+val | One frozen protocol | Refit on train+val | [D] |
| D21 | Primary metric macro-F1; full reporting suite (§13.1) | Imbalance-aware; each minority class counts equally | Accuracy | [D] |
| D22 | Protocol-freeze file gates test evaluation; access logged | Enforces test discipline mechanically | Honour-system | [D] |
| D23 | Cluster bootstrap (B=2,000), paired for comparisons | Handles correlated images; fair model comparison | Naive CIs; McNemar on images | [D] |
| D24 | Seeds: split 42; training 42 (Tier 0), 43/44 (Tier 2) | Simple, transparent | Seed shopping | [D] |
| D25 | File-based tracking (CSV/JSON), optional TensorBoard | Free, offline, Drive-durable | W&B/MLflow | [D] |
| D26 | Custom explicit training loop | LO-7; transparency | Lightning | [D] |
| D27 | Laptop CPU-only; Intel Arc iGPU not used | Avoids setup risk with no benefit | XPU backend | [D] |
| D28 | Cache on Drive; copy to Colab local disk per session | Avoids slow many-file Drive I/O | Streaming JPEGs from Drive | [D] |
| D29 | Grad-CAM + embedding analysis with numeric companions | Serves LO-1/LO-3 with measurable evidence | Visuals only | [D] |
| D30 | Random-init baseline: ResNet50, 60 epochs, LR 1e-3 | Isolates the value of pretraining | Omitting the control | [D] |

### 20.2 Unresolved decisions

| ID | Open question | Options and trade-offs | Provisional default | Resolve when / by |
|---|---|---|---|---|
| **U1** | Compute and time budget; how many tiers to run | No deadline stated; Colab availability is not guaranteed. More tiers = stronger evidence but more risk | Tier 0 → Tier 1 → Tier 2 as budget allows | Phase-1 benchmark and owner's schedule |
| **U2** | CPU DataLoader vs. GPU-side augmentation | CPU: simplest, no new dependency, but ~2 vCPUs may starve the GPU. GPU (custom ops or Kornia): fast, but extra code/dependency and a different augmentation implementation | CPU loader | Phase-1 loader benchmark (gate in §18) |
| **U3** | Checkpoint-selection metric | Val macro-F1 matches the target metric but is noisy with ~16–20 val images in df/vasc; val loss is smoother but not aligned with F1 | Val macro-F1, val CE tie-break | After Tier-0 curves; switch only before protocol freeze |
| **U4** | Variance protocol | Single split + 3 seeds (cheap, ignores split variance) vs. 7-fold rotating CV (captures split variance, ≈7× cost per config) | Single split; seeds in Tier 2; CV only for the 1–3 final configs if budget remains | After Tier 1 |
| **U5** | Include ConvNeXt-Tiny | Adds a BN-free, stronger backbone (learning value) vs. extra ≈1 h compute and one more comparison to explain | Excluded unless Tier 0+1 complete early | After Tier 1 |
| **U6** | Recalibrating provisional thresholds | Thresholds are estimates **[E]**; changing them is legitimate only before test exposure | One logged recalibration before protocol freeze | Before freeze |
| **U7** | High-resolution value | 288 vs. 320 vs. 384: more detail vs. quadratic cost (≈1.65× at 288, ≈2× at 320 **[E, arithmetic]**) | 288×288 | After measured throughput |
| **U8** | Dataset acquisition path in Colab | Official hosting (authoritative, may need manual steps) vs. Kaggle mirror (needs API token) vs. manual Drive upload | Official source; manual Drive upload as fallback | Phase 0 |
| **U9** | Class-weight exponent | 0.5 chosen on principle **[E]**, not evidence; E4 may favour another value. Re-running the Tier-0 matrix costs ≈1.5–2.5 h | 0.5; if E4 shows ≥ 0.02 val-macro-F1 advantage for another variant, document and decide on a rerun | After E4 (before freeze) |
| **U10** | ResNet50 V1 vs. V2 weights | V1: recipe-consistent across architectures; V2: higher ImageNet accuracy but possibly less transferable **[L]** | V1; E9 as optional check | Tier 2 |

---

## 21. Failure Modes and Mitigations

| Failure mode | Symptom | Mitigation |
|---|---|---|
| NaN/inf loss under AMP | Loss NaN, scaler skipping steps | Grad clipping; CE in fp32; lower LR; GradScaler logging |
| Frozen BN accidentally in train mode | FE metrics drift; stats change | Re-apply BN policy after each `train()`; test T-07 |
| Wrong label order / mismatch with weights | Per-class results nonsensical | Single constants module; T-03; class order in manifests |
| Class weights computed on full data | Subtle leakage | Computed inside training setup from train split only; T-05 |
| Colab assigns a non-T4 GPU or fewer resources | Timings differ | Record GPU in `env.json`; compare timings only within GPU type |
| Drive I/O stalls | Slow starts, partial writes | Local-disk cache; atomic checkpoint writes |
| Disconnect mid-epoch | Lost progress | Per-epoch checkpoints with RNG state; auto-resume |
| Overfitting minority classes | Train ≫ val gap on df/vasc | Augmentation, dropout, wd, best-checkpoint selection; report per-class |
| Validation noise drives checkpoint choice | Unstable selection | U3; report val curves; seeds in Tier 2 |
| Hidden dataset shortcuts | High scores, odd saliency | Grad-CAM audit; limitation statement |
| Silent non-determinism | Irreproducible deltas | Determinism flags; tolerance-based expectation; duplicate-run check |

---

## 22. Traceability: PRD Requirements → TRD Sections

| PRD items | TRD sections |
|---|---|
| FR-01–FR-06 (data, split) | §4, §5, §6 |
| FR-07–FR-11 (models, strategies, imbalance) | §8, §9 |
| FR-12–FR-15 (training, checkpoints, sweeps) | §10, §11 |
| FR-16–FR-20 (metrics, CIs, discipline, efficiency) | §13 |
| FR-21–FR-24 (analysis) | §14 |
| FR-25–FR-27, NFR-01–02, NFR-08 (reproducibility, deliverables) | §15, §16 |
| NFR-03–04 (resource, resilience) | §10.1, §18 |
| NFR-05 (validity) | §5, §13.4–13.5, §19 |
| NFR-06–07, NFR-09–10 | §16, §17 |
| Success criteria (PRD §11) | §13, §19 |
| Hypotheses H1–H5 (PRD §12) | §12 (E0–E5), §14 |
| Unresolved U1–U10 | §20.2 |

---

## 23. Hand-off to Subsequent Documents

| Document | Takes from this TRD | Must not alter |
|---|---|---|
| Implementation Plan | §3, §10, §12, §16 sequencing and per-session routine | Protocol parameters, freeze maps |
| Test Plan | §19 expanded to cases, fixtures, thresholds | Pass criteria stated in §19 unless justified |
| Tech Stack | §17 expanded with pinned versions and alternatives | Framework and tooling decisions D1, D25–D28 |
| CNN Architecture Selection | §9 expanded comparatively | Core set, weights version, freeze maps |
| Evaluation Strategy | §13 expanded to procedures and reporting templates | Primary metric, CI method, test discipline |
| Critical Technical Decisions | §20 expanded with deeper reasoning per decision | Decision outcomes (D-IDs) |
| Roadmap | PRD §16 phases mapped to §12 experiments | Exit gates and tier order |

---

## 24. Change Log

| Version | Date | Change | Justification |
|---|---|---|---|
| 1.0 | 2026-12-08 | Initial draft | n/a |

Any change to a decision in §20.1, a protocol parameter, or a freeze map requires a row here with: what changed, why, whether any test-set result had been observed, and the PRD/TRD sections affected.

---

## Appendix A: Phase-1 Verification Checklist

Items marked **[F]** above were recalled, not re-fetched. Confirm each before relying on it; amend this TRD (§24) if any differs.

| # | Item to verify | Method |
|---|---|---|
| 1 | 10,015 images; per-class counts; ≈7,470 unique lesions; image size 600×450 | Programmatic from metadata and files |
| 2 | One `dx` per `lesion_id`; `dx_type` distribution; age missing values | Programmatic |
| 3 | Dataset source URL/DOI, licence (CC BY-NC 4.0), attribution text | Open the official dataset page |
| 4 | Raw archive sizes; download feasibility from Colab (U8) | Trial download |
| 5 | Exact-duplicate images across lesion IDs | Content hashing |
| 6 | Torchvision weight enums and reported ImageNet top-1 for the four models | Torchvision model documentation page |
| 7 | Torchvision module names used by freeze maps and Grad-CAM targets | Print module trees on the installed version |
| 8 | Parameter counts after head replacement | Parameter-count script / test T-06 |
| 9 | Colab runtime: GPU model, VRAM, host RAM, vCPU count, preinstalled PyTorch/CUDA versions | Runtime inspection at session start |
| 10 | Throughput, VRAM, loader throughput (§18 gates) | Benchmark scripts |
| 11 | Deterministic-algorithms warnings on the installed stack | Run duplicate-run test T-13 |
| 12 | Grad-CAM library compatibility with installed PyTorch | Smoke test per architecture |
| 13 | Citations in PRD §17 (titles, venues, years) | Check against publisher pages |

## Appendix B: References
Same as PRD §17, plus torchvision model documentation (weights, recipes), scikit-learn documentation for `StratifiedGroupKFold` and metrics, and PyTorch documentation for reproducibility, AMP, and deterministic algorithms. All to be consulted for exact version-specific behaviour during Phase 0.
