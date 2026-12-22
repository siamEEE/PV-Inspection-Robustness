# Reproducibility and evidence

## Experiment matrix

| Track | Backbone | Input | Optimizer and LR | Batch | Epoch cap / patience | Runs |
|---|---|---|---|---:|---|---:|
| EL partition | ConvNeXt-Tiny | 224×224, grayscale → RGB, ImageNet standardization | AdamW 1e-4 | 32 | 40 / 7 | 30 |
| EL corrected transfer | ConvNeXt-Tiny | 224×224, same source transforms | AdamW 1e-4 | 32 | 40 / 7 | 18 |
| IR representation | EfficientNet-B0 | 128×128, cached channels, train-only standardization | AdamW 1e-3 | 128 | 25 / 5 | 15 |

All use weight decay 1e-4, cosine annealing to 1e-6, checkpoint selection by validation macro-F1 and seeds 17, 42, 123. EL uses unweighted cross-entropy and IR uses class-weighted cross-entropy. EL augmentations include random horizontal/vertical flips and small affine transformations; IR uses flips and 90° rotations of cached maps. CORAL weight = 1.0; DANN uses a scheduled gradient-reversal coefficient. See configurations and notebooks for implementation details.

The EL outer CV partition is generated with a fixed split seed; inner partitions and model training are seed-specific. EL outer grouped assignment searches balanced StratifiedGroupKFold splits. The corrected crystal transfer uses per-seed stratified splits and excludes candidate grouping. The IR split is fixed at 2026 (second split 2027) and is common across all representations and training seeds.

## On Kaggle

1. Import the corresponding notebook from `notebooks/`. Attach a [matching dataset](datasets.md).
2. Select an available GPU and turn internet ON, so ImageNet pretrained weights can be fetched.
3. Run in a fresh Kaggle session (do not mix old output directories).
4. Execute top to bottom. For CV, confirm 30 completed fold trainings and six per-seed rows; for corrected transfer confirm 18 trainings; for IR confirm 15/15.
5. Preserve generated manifests and registries alongside predictions. Training checkpoints are temporary in the original protocol.

The default input root is `/kaggle/input`. You may set the `PV_DATA_ROOT` environment variable to a different extracted dataset parent and `PV_CV_OUTPUT`, `PV_DOMAIN_OUTPUT` or `PV_IR_OUTPUT` to separate working directories. The corrected domain and IR notebook final ZIP-export cells still expect Kaggle's working directory. For fully local use, adapt those export paths. Install compatible PyTorch/torchvision binaries for the GPU environment before installing remaining dependencies. Exact historical package versions were not captured in the available artifacts.

The public CV notebook extracts the original relevant training cells, preserving the split and optimizer code; corrected domain and IR notebooks preserve the executed code with documentation changes and configurable roots. Notebooks have their outputs cleared. They have been syntax-checked, not rerun on GPU in this packaging step.

## Evidence bundles

Each track includes its final native summary/per-seed CSVs, configuration and run status. `predictions.zip` contains original held-out prediction CSVs. `training_records.zip` contains training histories and split manifests, plus IR confusion counts. Stored paths in EL CV/IR manifests were made dataset-relative; sample IDs, labels, assignments and predictions were unchanged. The CV registry/configuration is filtered to the final CV track only (other domain runs were superseded).

Run `python scripts/analyze_results.py` from the repo root after installing `requirements-analysis.txt`. It checks all 45 reported seed/condition macro-F1 values against the tables, computes ROC-AUC and binary ECE for EL, reconstructs IR row-normalized test confusion, produces Matplotlib bar charts, and adds a 2,000-replicate paired grouped CV bootstrap using the ordering-derived group proxy.

## Statistical interpretation

- Macro-F1 averages class F1; EL uses a fixed probability threshold of 0.5. Each CV seed's metric is evaluated on concatenated out-of-fold predictions, not on a simple average of fold F1 scores.
- ROC-AUC measures how well positive and negative examples are ranked; it does not ensure acceptable fixed-threshold decisions. Binary ECE uses ten equal-width probability bins, comparing the mean predicted positive probability with the observed positive fraction.
- Across-seed dispersion is sample SD (ddof=1), not a confidence interval.
- Corrected crystal-transfer bootstrap: paired target test samples within each seed, 2,000 replicates. IR bootstrap: paired test indices across all representations/seeds, 2,000 replicates. The interval reflects conditional uncertainty in the matched predictions, not independently collected modules or model retraining.
- CV group bootstrap (additional CPU audit): jointly resamples the 44 candidate groups, with the same drawn groups for each seed and protocol. The inferred groups do not establish true module independence.

## Limitations

EL and IR are independent benchmark tracks, not paired multimodal inference. ELPV's ordered candidate groups are not authoritative module identities. Crystal-transfer splits are ordinary stratified within each technology. IR images are stored intensity patterns without radiometric temperature calibration; the experiment concerns classification among anomalous images, not primary fault detection. Raw-plus-Sobel inputs were not evaluated. Domain adaptation effects are direction- and protocol-specific. No deployment, latency or real-world module-disjoint generalization claim is made.

## References

See [references.bib](references.bib) for the working bibliography and [datasets.md](datasets.md) for upstream dataset credits.
