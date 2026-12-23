# G3-R2 FE readiness record

## Frozen inputs and dataset provenance

The Kaggle mirror archive in the acquisition record is `archive (3).zip`, 5,582,914,511 bytes. Its local SHA-256 and the extracted metadata SHA-256 agree with the frozen data manifest. The metadata is byte-identical to the CSV embedded in the archive. The canonical JPEG member paths cover all 10,015 metadata image IDs once. The original metadata and split agree on every image ID, lesion ID and diagnosis. The active files are identified below.

| Artifact | SHA-256 |
| --- | --- |
| Acquisition ZIP | `9c3fffba9a8522470472d13216cf2d4df7f3634880e5ff4ba6f0ba52daf5ebad` |
| Original metadata | `06aee5e603d313ba69de38263053c792a1dff030eb9c44a96ceb477ceefb99a5` |
| Data manifest | `708559d98eb1940682c71b2f867a45c2ae4bfa64d18a377b9e7be93bbbbc0974` |
| Split manifest | `55ad8f08d7d13d1434435b5c9299e5f90155ee39fba3c9b1fb4ad472ebd001d9` |
| Cache | `04fc816ce4548a23e513b470a271d3bd9a2f609ef8f2f273dad9ac7495878fe8` |
| Cache index | `d70af55477d2d29e431839b94c4cb96755a661089a6e8174a84025b890457841` |

The existing files in `cache_rebuild/` have the same cache and index digests as the frozen artifacts. Their earlier timestamps and checksum sidecar support the rebuild claim. The older Phase 1 record described only a synthetic reproducibility test, and the original full build invocation was unavailable. The owner should record whether the existing rebuild artifacts are sufficient for T-16.3. The cache is `(10015, 224, 224, 3)` uint8. The production input verifier confirmed cache row and label alignment, seed-42 fold assignment, and 7,153/1,431/1,431 training/validation/test images. There are 7,470 lesions, zero cross-split lesion or group overlaps, and two exact content duplicate groups entirely within their splits. The recorded whole-dataset validation found 10,015 readable RGB images at 600×450. The current session uses its existing report for held-out image validity.

The three local V1 files matched the pinned architecture-specific SHA-256 values in `configs/models/`. Stage `resnet50-0676ba61.pth`, `densenet121-a639ec97.pth`, and `efficientnet_b0_rwightman-7f5810bc.pth` from the local PyTorch hub checkpoint directory into project Drive `weights_cache/` if needed. The three files stay out of Git.

The canonical publication is Tschandl, P., Rosendahl, C. & Kittler, H. (2018), *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*, *Scientific Data* 5, 180161. Cite that article and the archived dataset DOI. The ISIC 2018 challenge identifies the original 10,015-image training release as CC BY-NC and credits the ViDIR Group in the Department of Dermatology at the Medical University of Vienna. The newer ISIC HAM10000 collection contains 11,720 images and lists CC BY-NC 4.0. It is separate from the project's frozen mirror archive. [Dataset descriptor](https://doi.org/10.1038/sdata.2018.161), [Harvard Dataverse dataset](https://doi.org/10.7910/DVN/DBW86T), [ISIC challenge dataset and attribution](https://challenge.isic-archive.com/data/#2018), [ISIC HAM10000 collection](https://api.isic-archive.com/collections/212/).

The Harvard terms page presented a browser challenge. Kaggle's listing did not expose the licence to the browser tool. Independent sources identify the Kaggle mirror as CC BY-NC-SA 4.0. Confirm the mirror terms in the signed-in acquisition listing and record the noncommercial use scope before FE approval. Preserve the manifest's original `PENDING_VERIFICATION` field and attach the verified terms to the external source or M1 review. A checksum match confirms the acquired mirror bytes and does not establish byte equivalence to a separately downloaded Dataverse release. [Kaggle acquisition listing](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000), [Published mirror licence reference](https://proceedings.mlr.press/v267/dai25b.html).

## Local acceptance and pHash

The class-proportion audit now counts failed checks explicitly. All 14 checked rows passed, with validation/test class shares from 13.91% to 14.78% against 11.8–16.8%. All counts in this record come from the existing frozen split. The train-only weights in fixed label order are 2.61234, 2.08880, 1.42627, 4.41296, 1.41727, 0.57745, and 3.95673.

The existing pHash report compares 3,207 same-lesion pairs against sampled random pairs. The medians were 26 and 30, and the balanced calibration optimum was 36 with F1 0.667. The operational threshold of 8 was chosen to screen candidates conservatively. The two required comparisons reported 2,344 candidates at that threshold, including 1,120 train–validation and 1,224 train–test. The separate all-three-comparison record includes another 264 validation–test candidates. Prior review of all 18 distance-2 pairs found no obvious duplicates. The 4/6/8-distance pairs remain unreviewed. T-19.2 calls for a report of calibrated nearest-neighbour evidence. These counts and the prior review do not establish that perceptual near-duplicates are absent, and no new held-out visual review was performed.

Fifty original training and validation JPEGs sampled with seed 42 matched the recorded image hashes and cache arrays after Lanczos resize. The real training and validation loaders repeated their first batches at 0 and 2 workers with the same seed and produced finite FP32 normalized tensors. Two targeted test groups passed, 63 tests covering production readiness and data loading and 84 covering the engine, checkpoints, integration and leakage audit. T-04.6 has a pixel-rounding qualification. Over 1,000 seed-42 draws, the torchvision crop produced area fractions 0.79719–1.00000 and ratios 0.94762–1.05238. These satisfy the configured bounds after allowing half-pixel rounding on each side length. The observed pixels exceed the literal test limits at the edges. The owner should explicitly accept the rounding interpretation for M1. The 1,000 colour-jitter draws stayed in the configured factor range with hue disabled. Fifteen existing local EDA files were nonempty. The 28 overall and per-split class counts and all metadata missing-value counts agreed with the inputs. The 56 sample IDs were distinct and all mapped to the training split, with eight per class. All 56 sample IDs reproduced in order using seed 42. The RGB and dimension counts agreed with the validation report. The existing EDA-7 summary records non-interference. Independent before-and-after config snapshots were unavailable. The notebook rechecks the separate Drive inventory and leaves held-out images unopened.

## M1 and GPU budget

The Phase 1 results are measured T4 microbenchmarks. The full CPU augmentation and 2-worker loader delivered **271.30 img/s**. The fastest FFT model step was EfficientNet-B0 at **425.90 img/s**, so U2 required **511.08 img/s**. The measured loader reached 53.1% of the target. The experimental GPU augmentation delivered 149.07 img/s and lacks parity evidence. The frozen CPU augmentation stays selected in this proposal.

With 7,153 training rows, batch 64 and drop-last, an epoch consumes 7,104 training images across 111 steps. The measured CPU loader implies 26.2 seconds per epoch. The table uses the measured FFT model speed as a proxy for FE and PFT. Estimated base compute time ranges from perfect overlap to fully serial input and GPU work, before validation and Drive writes.

| Architecture | Measured FFT img/s | FE, 15 epochs | PFT, 25 epochs | FFT, 30 epochs |
| --- | ---: | ---: | ---: | ---: |
| ResNet50 | 281.74 | 6.5–12.8 min | 10.9–21.4 min | 13.1–25.7 min |
| DenseNet121 | 231.58 | 7.7–14.2 min | 12.8–23.7 min | 15.3–28.4 min |
| EfficientNet-B0 | 425.90 | 6.5–10.7 min | 10.9–17.9 min | 13.1–21.4 min |
| Total | | 20.8–37.8 min | 34.6–63.0 min | 41.5–75.6 min |

The no-overhead estimate for all nine E0 runs is about **97–176 minutes**. Budget roughly **25–50 minutes for the three FE runs** and **115–230 minutes for all nine E0 runs** with an explicit planning allowance of 5–15 seconds per epoch for validation and persistence. That allowance is an estimate. Cache transfer, readiness checks, E3, interruptions and retries are outside those windows. Re-estimate with the actual session's first FE epoch, including checkpoint latency, and record any observed overrun of the 30-minute per-run target.

**Proposed M1 disposition for owner decision.** Re-run the comparable T4 loader check and the bounded three-architecture CUDA probes. If U2 remains unmet, retain the failed numeric result and authorize only the three seed-42 E0 FE runs after the applicable Phase 1 evidence, source/licence, storage, runtime, frozen data and V1 weight checks are reviewed and the bounded CUDA and persistence checks pass. Preserve the frozen model, split, CPU augmentation, batch, loss and epoch settings. Use the first FE epoch's observed rate and total wall time to update the budget, and measure host RAM with the real loader workers active. Record any agreement to collect production host RAM during FE under T-15.4 and whether any unresolved Phase 1 check is a launch blocker. Reconsider the six PFT/FFT runs separately. The owner supplies the disposition reference in the external approval record. A performance disposition permits the scoped FE launch while the U2 failure remains recorded and M1 remains open. Reserve the milestone tag for the authoritative M1 closure decision.

## Timing of remaining requirements

- **Before FE** Complete the licence record and the M1 acceptance or explicitly scoped disposition. Review and pin the pushed checkout, verify the Colab core pins, GPU, storage, input and V1 weight hashes, transfer, current throughput and VRAM, and review CUDA AMP, checkpoint recovery, the bounded CUDA allocator and C6 recovery probe, and Drive evidence. The Phase 1 EDA and frozen-data evidence remain part of the M1 review. Obtain the external FE authorization for the three exact IDs.
- **During FE** Observe the first committed epoch, full worker-inclusive host RAM, actual effective throughput, write latency, scaler skips, queue health and elapsed time. Any deferral of a required pre-FE check needs the owner's explicit approval.
- **After FE, before M2 or downstream use as applicable** Verify each completed FE backbone against its V1 weights (T-25.4), completion criteria and validation floors. The plan schedules the real-data sanity runs and duplicate FE after P2.10, and lists the real-data P2.15 resume experiment in S3 after the FE session. The bounded generated-input CUDA check complements T-09.3. It leaves the short real-run comparison outstanding for the M2 gate. Use owner-approved scheduling if a stricter launch rule applies. Hold the six later runs for their own review and authorization.

See [ordered Colab cells](Colab_FE_Readiness.md) and the [exact staging inventory](Colab_Staging_Inventory.md).
