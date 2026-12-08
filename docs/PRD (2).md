# Product Requirements Document (PRD)
## Transfer Learning for Medical Image Classification Using HAM10000

| Field | Value |
|---|---|
| Version | 1.0 (draft for approval) |
| Date | 2026-12-08 |
| Companion document | `TRD.md` (technical specification; this PRD defers all implementation detail to it) |
| Audience | Project owner (learner/engineer); future reviewers of the project report |
| Intended use of the system | Education and research only. **Not a diagnostic device; not validated for clinical use.** |

### Evidence-quality legend

Every non-trivial claim carries a tag so its reliability is explicit.

| Tag | Meaning |
|---|---|
| **[F]** | Fact: established property of the dataset, library, or hardware. Recalled from documentation, **not re-fetched during authoring**; each [F] item that gates a decision is in the Phase-1 verification checklist (TRD Appendix A). |
| **[L]** | Literature-supported: widely reported in published work. Exact citation must be confirmed before being quoted in the final report. |
| **[E]** | Engineering estimate or assumption: unverified until measured in this project. |
| **[D]** | Project decision: chosen with rationale; changeable only through the change log (Section 18). |

---

## 1. Executive Summary

Build a reproducible experimental study that adapts ImageNet-pretrained CNNs to 7-class dermoscopic skin-lesion classification on HAM10000, comparing **three adaptation strategies** (feature extraction, partial fine-tuning, full fine-tuning) across **three core architectures** (ResNet50, DenseNet121, EfficientNet-B0; ConvNeXt-Tiny is an optional gated fourth) **[D]**.

The project's value is the *quality of the experimental evidence and the understanding gained*, not a leaderboard score. Three design commitments follow from that:

1. **Leakage-safe evaluation.** HAM10000 contains multiple images of the same lesion **[F]**; all splits are made at lesion level.
2. **Statistically honest comparison.** Test classes are tiny (tens of images), so every headline number is reported with lesion-clustered confidence intervals, and architecture or strategy "wins" require evidence beyond noise.
3. **Resource-realistic scope.** Everything must run on a free-tier-class Colab T4 and a 16 GB laptop; work is organised in priority tiers so a defensible result exists even if compute runs out.

---

## 2. Background and Problem Statement

### 2.1 Dataset context
- HAM10000 ("Human Against Machine with 10000 training images") contains **10,015 dermoscopic images** of pigmented skin lesions in **7 diagnostic classes**, 600×450 px JPEG **[F]** (Tschandl, Rosendahl, Kittler, *Scientific Data*, 2018).
- Class distribution **[F]** (verified programmatically in Phase 1):

| Class code | Meaning | Images | Share |
|---|---|---:|---:|
| nv | Melanocytic nevi | 6,705 | 66.95% |
| mel | Melanoma | 1,113 | 11.11% |
| bkl | Benign keratosis-like lesions | 1,099 | 10.97% |
| bcc | Basal cell carcinoma | 514 | 5.13% |
| akiec | Actinic keratoses / intraepithelial carcinoma | 327 | 3.27% |
| vasc | Vascular lesions | 142 | 1.42% |
| df | Dermatofibroma | 115 | 1.15% |

- Imbalance ratio nv:df ≈ 58:1. A classifier that always predicts `nv` scores **66.95% accuracy**, so accuracy alone is a misleading metric.
- About 7,470 unique lesions are covered by 10,015 images (≈1.34 images/lesion) **[F]**. Images of one lesion are near-duplicates in practice, so random image-level splitting leaks information from train to test **[L]**.
- Metadata (lesion_id, dx, dx_type, age, sex, localization) is provided. Diagnoses are confirmed by histopathology in over half of cases; the rest by follow-up, expert consensus, or confocal microscopy **[F]**.
- Skin-lesion datasets are reported to contain acquisition artifacts (rulers, ink marks, vignettes) that models can exploit as shortcuts **[L]**.

### 2.2 Problem statement
Training a deep CNN from scratch on ~7,000 imbalanced training images is data-inefficient and unstable. Transfer learning from ImageNet is the standard remedy, but how much is gained depends on *how* the pretrained model is adapted (frozen vs. partially vs. fully trainable), on the architecture, and on whether evaluation is leakage-free. The project must answer, with valid evidence:

> *How do pretrained CNNs adapt to dermoscopic imagery, which adaptation strategy and architecture give the best trade-off between predictive performance, per-class reliability (especially melanoma), and compute cost, and how trustworthy are those conclusions given the dataset's size, imbalance, and structure?*

---

## 3. Goals, Non-Goals, Learning Objectives

### 3.1 Goals
| ID | Goal |
|---|---|
| G1 | Implement transfer learning end to end (data to evaluated models) for HAM10000 using pretrained CNNs. |
| G2 | Compare feature extraction, partial fine-tuning, and full fine-tuning across ≥3 architectures under an identical, fair protocol. |
| G3 | Produce scientifically valid evaluation: lesion-level splits, imbalance-aware metrics, confidence intervals, test-set discipline. |
| G4 | Quantify the benefit of transfer learning (vs. random initialisation) and the effect of data leakage (vs. a deliberately leaky split). |
| G5 | Explain *why* models behave as they do via qualitative analysis (Grad-CAM, embedding visualisation, error analysis). |
| G6 | Deliver reproducible, documented experiments runnable within the stated resources. |

### 3.2 Non-goals
- State-of-the-art leaderboard performance; ensembling tricks for its own sake; heavy hyper-parameter search.
- Clinical validity, regulatory readiness, deployment, or any claim of diagnostic utility.
- Vision-transformer or foundation-model comparisons; metadata (age/sex/site) fusion; lesion segmentation.

### 3.3 Learning objectives (each maps to evidence in the final report)
| ID | Learning objective | Evidence produced |
|---|---|---|
| LO-1 | Understand what is transferred: frozen ImageNet features vs. adapted features | FE vs. PFT vs. FFT comparison; embedding visualisation (t-SNE) before/after fine-tuning |
| LO-2 | Understand BatchNorm behaviour under freezing and fine-tuning | Documented BN-mode policy; optional BN ablation if time permits |
| LO-3 | Understand architecture trade-offs (residual, dense, compound-scaled) | Accuracy/compute table; per-architecture Grad-CAM |
| LO-4 | Understand class imbalance handling and metric choice | Weighting ablation; per-class metrics; accuracy-vs-macro-F1 discussion |
| LO-5 | Understand data leakage and its inflation of metrics | Leaky-split demonstration run |
| LO-6 | Understand statistical uncertainty on small classes | Cluster-bootstrap CIs; paired comparisons |
| LO-7 | Practise reproducible ML engineering under Colab constraints | Resumable checkpoints, seeded runs, run manifests |

---

## 4. Users and Stakeholders

| Stakeholder | Interest |
|---|---|
| Project owner (single user) | Learning, defensible results, reusable codebase |
| Reviewers / evaluators of the report | Methodological validity, reproducibility, honest reporting |
| Codex (limited-access coding assistant) | Used for scaffolding and test drafting only; the project must not depend on it **[D]** |

---

## 5. Scope

### 5.1 In scope (with priority tiers)
Tiers define execution order and what constitutes a minimally complete project (details: TRD §12).

| Tier | Contents |
|---|---|
| **Tier 0 (must)** | Data acquisition and validation; lesion-level split; preprocessing cache; 3 architectures × 3 strategies at default hyper-parameters (9 runs, one seed); full metric suite with cluster-bootstrap CIs; one random-init baseline; documentation of results |
| **Tier 1 (should)** | Bounded learning-rate sweeps; loss-weighting ablation; leaky-split demonstration; Grad-CAM; embedding visualisation; error analysis |
| **Tier 2 (could)** | Multiple training seeds for final configs; higher-resolution ablation; ConvNeXt-Tiny; probability-averaging ensemble; calibration analysis; ResNet50 V2-weights check; k-fold cross-validation |

### 5.2 Out of scope
Deployment/serving, web UIs, APIs, mobile inference, external-dataset validation (e.g., ISIC 2019/2020), multi-modal inputs, test-time augmentation, mixup/CutMix, self-supervised pretraining, paid compute, proprietary data.

### 5.3 Future work (explicitly deferred)
External validation on other open dermoscopy archives; metadata fusion; calibration/uncertainty methods; Vision Transformers; lesion-level (multi-image) aggregation.

---

## 6. Constraints and Assumptions

### 6.1 Resource constraints
| Resource | Specification | Implication |
|---|---|---|
| Training compute | Google Colab, NVIDIA T4 (~16 GB VRAM) **[F]** | fp16 AMP (T4 lacks efficient bf16) **[F]**; modest batch sizes |
| Colab limits | Limited session length, idle disconnects, ~12–13 GB host RAM, ~2 vCPUs on free tier **[E]** (not guaranteed) | Resumable checkpoints; in-RAM data cache; minimise CPU-heavy augmentation |
| Local machine | Intel Core Ultra 5 125H, 16 GB RAM, Intel Arc iGPU | CPU-only for data prep, unit tests, analysis; no reliance on iGPU training **[D]** |
| Coding assistant | Codex, limited access | Scaffolding/tests only; all output human-reviewed |
| Data | Open-source only, primarily HAM10000 | Image-only inputs; no external data |
| Budget | No paid GPUs or services | No cloud training, no paid experiment trackers |

### 6.2 Assumptions
| ID | Assumption | Validation |
|---|---|---|
| A-01 | HAM10000 can be downloaded from a public source and its licence permits non-commercial research/educational use (CC BY-NC 4.0) **[F]** | Phase-1 checklist (TRD App. A) |
| A-02 | Torchvision ImageNet weights are obtainable in Colab without paid access **[F]** | Phase-1 smoke test |
| A-03 | Aggregate GPU time for Tier 0 ≈ 1.5–2.5 h; Tier 1 adds ≈ 4–6 h; Tier 2 adds ≈ 6–8 h **[E]** | Measured in Phase-1 benchmark; plan re-scoped if >50% off |
| A-04 | Colab sessions can be resumed from Drive checkpoints without loss of experimental validity | Resume-equivalence test (TRD §19) |
| A-05 | No fixed external deadline has been specified | Open (U1) |

---

## 7. Functional Requirements

Priority uses MoSCoW (M/S/C = must/should/could) aligned to tiers (M=Tier 0, S=Tier 1, C=Tier 2). "Acceptance" must be objectively checkable.

### 7.1 Data
| ID | Pri | Requirement | Acceptance |
|---|---|---|---|
| FR-01 | M | Acquire HAM10000 images and metadata from an official/open source and record provenance | Source URL/DOI, file checksums, and download date logged in `data_manifest` |
| FR-02 | M | Validate dataset integrity | Automated checks pass: 10,015 images; 7 classes with expected counts; every metadata row has a readable image; each lesion_id maps to exactly one class |
| FR-03 | M | Create train/val/test splits **grouped by lesion_id** and stratified by class | Zero lesion overlap between any two splits (asserted); per-class proportions within agreed tolerance (TRD §5) |
| FR-04 | M | Persist the split as a versioned manifest | Manifest file with SHA-256 recorded in every run's metadata |
| FR-05 | M | Preprocess images into a fixed-resolution cache | Cache reproducible from raw data by one command; shape/dtype verified |
| FR-06 | S | Provide a deliberately leaky (image-level random) split for demonstration only | Stored separately; excluded from all model-selection logic |

### 7.2 Modelling
| ID | Pri | Requirement | Acceptance |
|---|---|---|---|
| FR-07 | M | Load ImageNet-pretrained ResNet50, DenseNet121, EfficientNet-B0 and replace the classifier with a 7-way head | Output logits shape (N,7); parameter counts logged |
| FR-08 | M | Support three strategies per architecture: feature extraction (FE), partial fine-tuning (PFT), full fine-tuning (FFT) | Trainable-parameter counts match the freeze map (TRD §9.4); frozen BN layers verified in eval mode |
| FR-09 | M | Handle class imbalance with a documented method | Method, weights, and rationale recorded in run config |
| FR-10 | M | Support a random-initialisation baseline for one architecture (ResNet50) | Run completes under the same protocol |
| FR-11 | C | Support ConvNeXt-Tiny as optional fourth architecture | Gated on U5 |

### 7.3 Training
| ID | Pri | Requirement | Acceptance |
|---|---|---|---|
| FR-12 | M | Train with mixed precision, defined optimiser/scheduler, fixed epoch budgets | Config-driven; no hard-coded hyper-parameters |
| FR-13 | M | Checkpoint every epoch (last) and on best validation score; resume after interruption | Killing and resuming a run reproduces the uninterrupted trajectory within tolerance |
| FR-14 | M | Select checkpoints using validation data only | Test data inaccessible to training/selection code paths |
| FR-15 | S | Run bounded LR sweeps per strategy/architecture | Sweep grid and selection rule fixed before running |

### 7.4 Evaluation and analysis
| ID | Pri | Requirement | Acceptance |
|---|---|---|---|
| FR-16 | M | Report metrics: macro-F1 (primary), balanced accuracy, per-class precision/recall/F1, melanoma sensitivity and specificity, macro AUROC and PR-AUC, MCC, accuracy, confusion matrices | Generated by one evaluation script from saved predictions |
| FR-17 | M | Report 95% confidence intervals via lesion-level cluster bootstrap | CIs present for all headline metrics |
| FR-18 | M | Enforce test-set discipline: test metrics computed only after protocol freeze, logged | Test-access log exists; no config changes after test evaluation without a recorded amendment |
| FR-19 | M | Compare configurations using paired bootstrap differences | Comparison table with ΔCI |
| FR-20 | M | Report efficiency: parameters, trainable parameters, epoch time, inference throughput, peak GPU memory | Table in final report |
| FR-21 | S | Grad-CAM visualisations for correct and incorrect predictions per class | Saved figure sets for ≥1 model per architecture |
| FR-22 | S | Embedding visualisation (pretrained vs. fine-tuned features) | t-SNE/UMAP figure per architecture |
| FR-23 | S | Error analysis: dominant confusion pairs; melanoma false negatives | Written analysis with examples |
| FR-24 | C | Calibration (ECE, reliability diagram); probability-averaging ensemble | Reported if executed |

### 7.5 Reproducibility and documentation
| ID | Pri | Requirement | Acceptance |
|---|---|---|---|
| FR-25 | M | Seed all randomness; log environment | Per-run `env.json` (library versions, GPU, commit hash, config, split hash) |
| FR-26 | M | Store per-run artifacts: config, per-epoch metrics, best checkpoint, test/val prediction probabilities | Complete run directory for every reported number |
| FR-27 | M | Deliver the nine planned Markdown documents, mutually consistent | Cross-document consistency review passed |

---

## 8. Non-Functional Requirements

| ID | Category | Requirement | Verification |
|---|---|---|---|
| NFR-01 | Reproducibility | Same seed + same environment reproduces macro-F1 within ±0.02 (bitwise determinism not promised on GPUs) **[E]** | Duplicate-run check on one config |
| NFR-02 | Reproducibility | Entire pipeline re-creatable from repo + raw data + configs | Fresh-Colab dry run |
| NFR-03 | Resource | Each single run ≤ 30 min on T4 **[E]**; no run requires > ~10 GB host RAM or > 14 GB VRAM | Phase-1 benchmark |
| NFR-04 | Resilience | Any Colab disconnect loses ≤ 1 epoch of work | Checkpoint-resume test |
| NFR-05 | Validity | No information flow from val/test data into training, preprocessing statistics, class weights, or hyper-parameter choices (except val for selection) | Leakage unit tests; label-shuffle sanity run |
| NFR-06 | Maintainability | Code modular, config-driven, type-hinted, ≤ one responsibility per module | Review checklist |
| NFR-07 | Portability | Unit tests and data prep run on CPU-only laptop | CI-less local run |
| NFR-08 | Transparency | Every reported metric traceable to a run directory and predictions file | Report-to-run mapping table |
| NFR-09 | Licensing | Use only open-source tools; respect dataset licence/attribution | Licence note in report |
| NFR-10 | Simplicity | No component without a stated purpose tied to a goal or LO | Design-review rule: "purpose or remove" |

---

## 9. Data, Ethics, and Compliance

- **Licence/attribution [F, verify]:** HAM10000 is distributed under CC BY-NC 4.0; cite Tschandl et al. 2018. Use here is non-commercial and educational.
- **Privacy:** Dataset is public and de-identified; no additional patient data is collected or used.
- **Intended-use statement:** All reports and outputs carry the disclaimer that the system is a learning/research artefact, not a medical device.
- **Bias and generalisation limits [L]:** Images originate from two clinical sites (Vienna, Austria; Queensland, Australia) **[F]**, and the cohort is reported to under-represent darker skin tones and other acquisition devices **[L]**. Findings must not be generalised beyond this distribution; the report must state this limitation.
- **Known dataset hazards:** acquisition artifacts/shortcuts **[L]**; label provenance varies by `dx_type`; no patient identifier is provided, so patient-level leakage across lesions cannot be fully excluded **[F]**. These are documented as validity threats, not solved.

---

## 10. Approach Summary

(Technical detail and justification: `TRD.md`.)

### 10.1 Architecture shortlist
| Architecture | Design idea | Role in study | Tier |
|---|---|---|---|
| ResNet50 | Residual bottleneck blocks | Canonical, widely benchmarked baseline | 0 |
| DenseNet121 | Dense feature reuse; compact parameter count | Popular in medical imaging; contrasts with residual design | 0 |
| EfficientNet-B0 | Compound-scaled MBConv + SE | Efficiency-oriented; strong accuracy per FLOP | 0 |
| ConvNeXt-Tiny | Modernised ConvNet (LayerNorm, large kernels) | Tests whether a stronger recent pretrained backbone helps; no BatchNorm complication | 2 (gated, U5) |

Three architectures are recommended because they span three distinct design philosophies at tractable cost, while a fourth adds marginal learning value relative to compute **[D]**. VGG (very large FC layers), Inception (non-standard input size), and MobileNet (redundant with EfficientNet) are excluded.

### 10.2 Experimental design
- Strategies: FE (frozen backbone, train head), PFT (unfreeze last stage(s) + head), FFT (all layers, discriminative learning rates).
- Core matrix: 3 architectures × 3 strategies = 9 runs (Tier 0), identical data, split, loss, augmentation, epoch policy, and selection metric.
- Controls and ablations: random-init baseline; class-weighting variants; leaky-split demonstration; optional resolution/seed/weights ablations.

---

## 11. Success Criteria

### 11.1 Performance targets (test set, lesion-level split)
These are **provisional engineering targets [E]**, not literature-verified benchmarks. They may be recalibrated once, **before any test-set evaluation**, after the Tier-0 validation results are known, via a logged amendment (Section 18). After test evaluation they are frozen. Missing a target triggers diagnosis and reporting, never post-hoc threshold changes.

| Metric (best configuration) | Minimum | Target | Stretch |
|---|---:|---:|---:|
| Macro-F1 (primary) | ≥ 0.60 | ≥ 0.70 | ≥ 0.78 |
| Balanced accuracy (macro recall) | ≥ 0.65 | ≥ 0.75 | ≥ 0.82 |
| Melanoma recall (sensitivity) | ≥ 0.60 | ≥ 0.70 | ≥ 0.80 |
| Macro AUROC (one-vs-rest) | ≥ 0.90 | ≥ 0.95 | ≥ 0.97 |
| Accuracy (secondary) | ≥ 0.80 | ≥ 0.85 | ≥ 0.89 |

Mandatory sanity floor: every trained configuration must beat the majority-class baseline on macro-F1 and balanced accuracy (the majority classifier scores ≈0.11 macro-F1 and 0.143 balanced accuracy, by arithmetic from the class shares), or be investigated as a defect.

### 11.2 Comparative and analytical criteria
- All 9 core runs completed, evaluated once on test, and reported with 95% cluster-bootstrap CIs.
- Architecture/strategy rankings stated only where the paired-bootstrap ΔCI excludes zero; otherwise reported as statistically indistinguishable, with the cheaper option preferred.
- Transfer benefit (pretrained vs. random init) and leakage inflation (leaky vs. valid split) each quantified with CIs (Tier 0/1).
- At least one qualitative analysis (Grad-CAM or embeddings) interpreted, including at least one documented failure mode.

### 11.3 Learning and process criteria
- Each LO-1…LO-7 answered by identifiable evidence in the final report.
- Reproducibility: duplicate-run check within NFR-01 tolerance; fresh-environment dry run succeeds.
- Documentation: nine documents delivered, consistent, with every deviation recorded in change logs.

---

## 12. Pre-Registered Hypotheses

Stated before experiments so results are interpreted against them, not rationalised afterwards. All are hypotheses, not facts.

| ID | Hypothesis | Basis |
|---|---|---|
| H1 | Fine-tuning (PFT/FFT) clearly outperforms feature extraction in macro-F1 | Domain gap between natural images and dermoscopy **[L]** |
| H2 | FFT ≥ PFT, but the difference may fall within CI width | Small data; risk of overfitting when unfreezing everything **[E]** |
| H3 | Differences between strategies exceed differences between architectures | Common transfer-learning finding **[L]**, to be tested here |
| H4 | Random-split (leaky) evaluation reports inflated metrics vs. lesion-level split | Near-duplicate images per lesion **[L]** |
| H5 | Pretrained initialisation beats random init, with a larger gap for minority classes | Data scarcity in minority classes **[E]** |

---

## 13. Deliverables

| Deliverable | Description |
|---|---|
| Nine Markdown documents | PRD, TRD, Implementation Plan, Test Plan, Tech Stack, CNN Architecture Selection and Justification, Evaluation Strategy, Critical Technical Decisions, Phase-by-Phase Roadmap |
| Source repository | Modular package, configs, thin Colab driver notebooks, unit tests |
| Data artifacts | Split manifest, preprocessing cache recipe, data manifest |
| Experiment artifacts | Per-run directories (config, metrics, checkpoints, predictions, env) |
| Results package | Metric tables with CIs, comparison tables, confusion matrices, efficiency table |
| Analysis figures | Learning curves, Grad-CAM panels, embedding plots, error-analysis examples |
| Final report | Findings against hypotheses H1-H5 and LO-1…LO-7, limitations, intended-use disclaimer |

---

## 14. Risks and Mitigations

| ID | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| R-01 | Colab disconnects / quota exhaustion interrupt runs | High | Medium | Per-epoch resumable checkpoints on Drive; tiered execution; short runs |
| R-02 | CPU-bound input pipeline (≈2 vCPUs) starves the GPU | Medium | High | In-RAM uint8 cache; light augmentations; Phase-1 throughput benchmark; GPU-augmentation fallback (U2) |
| R-03 | Test classes too small (≈16-20 images for df/vasc) → noisy per-class metrics | Certain | Medium | Cluster-bootstrap CIs; conclusions limited to what CIs support; optional k-fold CV (U4) |
| R-04 | Residual leakage (same patient, multiple lesions; near-duplicate images across lesion IDs) | Medium | Medium | Lesion-level grouping; exact-duplicate hash check; disclosed as limitation |
| R-05 | Shortcut learning on artifacts inflates performance | Medium | Medium | Grad-CAM inspection; error analysis; limitation statement |
| R-06 | Hyper-parameter tuning leaks into test | Low | High | Freeze protocol before test; test-access log; label-shuffle sanity |
| R-07 | Scope creep ("sophistication") | Medium | Medium | NFR-10 purpose rule; tiering; non-goals list |
| R-08 | Compute estimates wrong by >2× | Medium | Medium | Phase-1 benchmark → re-scope tiers (U1) |
| R-09 | Dataset download blocked/slow in Colab | Low | Medium | Alternative source or manual Drive upload (U8) |
| R-10 | Over-claiming from provisional thresholds | Medium | Medium | Amendment rule; report CIs; disclaimers |

---

## 15. Unresolved Decisions

Full options, trade-offs, defaults, and resolution triggers are in **TRD §20**. Listed here so the PRD's scope is explicit about what is still open.

| ID | Open decision | Provisional default |
|---|---|---|
| U1 | Compute/time budget and how many tiers to execute | Execute Tier 0, then Tier 1, then Tier 2 as budget allows |
| U2 | CPU DataLoader vs. GPU-side augmentation | CPU DataLoader; switch if benchmark shows GPU starvation |
| U3 | Checkpoint-selection metric (val macro-F1 vs. alternatives) | Val macro-F1 with val loss tie-break |
| U4 | Variance protocol (single split + seeds vs. k-fold CV) | Single split; 3 seeds in Tier 2; k-fold only if budget remains |
| U5 | Include ConvNeXt-Tiny | Excluded unless Tier 0+1 finish with budget to spare |
| U6 | Recalibration of provisional thresholds | One pre-test recalibration allowed |
| U7 | Higher-resolution value for ablation | 288×288 pending throughput |
| U8 | Dataset acquisition path in Colab | Official source; manual Drive upload fallback |
| U9 | Class-weight exponent | 0.5 (inverse-square-root), tested by ablation |
| U10 | ResNet50 weights version | V1 for cross-architecture consistency; V2 as optional check |

---

## 16. Milestones (High Level)

Detailed tasks, dependencies, and completion criteria belong to the Roadmap and Implementation Plan documents; the structure below fixes only the sequence and exit gates.

| Phase | Purpose | Exit gate |
|---|---|---|
| 0. Setup and verification | Repo, environments, dataset access, Phase-1 verification checklist | Checklist items confirmed or amended |
| 1. Data pipeline | Validation, lesion-level split, cache, loaders, throughput benchmark | Data tests green; benchmark recorded; U2 resolved |
| 2. Baselines | Majority baseline, FE runs, random-init baseline, eval pipeline | Metrics + CI machinery verified on baselines |
| 3. Fine-tuning | PFT and FFT runs, default hyper-parameters | Tier-0 matrix complete on validation set |
| 4. Tuning and ablations | LR sweeps, weighting, leakage demo, optional seeds/resolution | Protocol frozen and logged |
| 5. Final evaluation | One-shot test evaluation; statistics | Test-access log closed |
| 6. Analysis and reporting | Grad-CAM, embeddings, error analysis, final report | Success criteria checked; documents consistent |

---

## 17. References
1. Tschandl P., Rosendahl C., Kittler H. *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data 5, 180161 (2018). **[F]**
2. Codella N. et al. *Skin Lesion Analysis Toward Melanoma Detection 2018: ISIC challenge.* arXiv:1902.03368 (context for HAM10000-derived benchmark). **[L, verify]**
3. Kornblith S., Shlens J., Le Q. *Do Better ImageNet Models Transfer Better?* CVPR 2019. **[L, verify]**
   Kornblith S., Chen T., Lee H., Norouzi M. *Why Do Better Loss Functions Lead to Less Transferable Features?* NeurIPS 2021 (cited in TRD §9.2 on training-recipe effects on transferability). **[L, verify]**
4. Bissoto A. et al. *(De)Constructing Bias on Skin Lesion Datasets.* CVPR Workshops 2019. **[L, verify]**
5. He K. et al. *Deep Residual Learning.* CVPR 2016; Huang G. et al. *Densely Connected Convolutional Networks.* CVPR 2017; Tan M., Le Q. *EfficientNet.* ICML 2019; Liu Z. et al. *A ConvNet for the 2020s.* CVPR 2022. **[F]**

---

## 18. Change Log and Amendment Rules

| Version | Date | Change | Justification |
|---|---|---|---|
| 1.0 | 2026-12-08 | Initial draft | n/a |

**Amendment rule:** any change to goals, success thresholds, scope tiers, or pre-registered hypotheses after approval requires a new row here stating what changed, why, and whether any test-set result had already been observed. Changes made after test evaluation must be labelled *post-hoc* in the final report.
