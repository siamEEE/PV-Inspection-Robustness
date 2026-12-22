<div align="center">

# PV Inspection Robustness

**Robust deep learning for photovoltaic defect inspection**  
*Electroluminescence · Infrared thermography · Domain adaptation · Representation analysis*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-GPU-20BEFF?style=flat-square&logo=kaggle&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Sobel-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Experiments](https://img.shields.io/badge/Principal_trainings-63-167C80?style=flat-square)

[Overview](#overview) · [Methodology](#methodology) · [Results](#results) · [Reproduce](#reproduce) · [Repository](#repository-structure)

<table>
<tr>
<td width="58%" align="center"><img src="assets/el_samples.png" alt="ELPV cell images across crystal technologies and four defect probability annotations" width="100%"><br><b>Electroluminescence (EL)</b><br>Monocrystalline and polycrystalline cells</td>
<td width="42%" align="center"><img src="assets/ir_samples.png" alt="Thermal anomaly patches from InfraredSolarModules in false color" width="82%"><br><b>Infrared (IR)</b><br>Representative module anomalies</td>
</tr>
</table>

<sub>Actual dataset specimens, not synthetic or generated images. Thermal colors are visualizations of recorded grayscale intensity, not calibrated temperatures. Dataset credits: <a href="https://github.com/zae-bayern/elpv-dataset">ELPV</a> (CC BY-NC-SA 4.0) and <a href="https://github.com/RaptorMaps/InfraredSolarModules">Raptor Maps</a> (MIT); see <a href="docs/datasets.md">dataset documentation</a>.</sub>

</div>

## Overview

High accuracy on a conventional test split does not guarantee reliable photovoltaic inspection after the data distribution or input representation changes. This project studies **how evaluation design, crystal technology, and thermal preprocessing influence measured classifier reliability**.

Rather than introduce another CNN architecture or combine two unpaired datasets into a multimodal network, the study uses two established backbones under controlled experimental protocols:

| | Electroluminescence (EL) | Infrared (IR) |
|:--|:--|:--|
| Dataset | 2,624 ELPV cell images | 10,000 anomalous thermal patches |
| Backbone | ImageNet-pretrained ConvNeXt-Tiny | ImageNet-pretrained EfficientNet-B0 |
| Task | Binary defective vs. functional classification | Four-class anomaly classification |
| Focus | Partition sensitivity and bidirectional crystal transfer | Intensity and Sobel representation ablation |
| Principal model trainings | 30 CV + 18 domain transfer | 15 ablation trainings |

### What this study contributes

- **Partition sensitivity:** compare ordinary stratified five-fold CV with an ordering-derived grouped protocol. Candidate groups are a sensitivity proxy, **not verified module identities**.
- **Crystal-domain robustness:** evaluate mono→poly and poly→mono source-only, Deep CORAL, and DANN against supervised target-trained references. Examine fixed-threshold classification, ranking quality and probability calibration separately.
- **Controlled thermal representation analysis:** isolate raw intensity, per-image normalization, explicit Sobel magnitude, gradient-only input and gradient-channel position under the same classifier and split.
- **Auditable experiments:** retain per-seed metrics, held-out prediction archives, training histories, split manifests and paired-bootstrap tables. Three seeds (17, 42, 123) are used for the principal comparisons.

## Methodology

<table>
<tr>
<td width="50%" valign="top" align="center"><b>EL: partition and crystal-transfer protocols</b><br><img src="assets/el_methodology.png" alt="EL methodology; ordinary/grouped and mono/poly transfer" width="96%"></td>
<td width="50%" valign="top" align="center"><b>IR: five input representations</b><br><img src="assets/ir_methodology.png" alt="IR representation classification methodology" width="96%"></td>
</tr>
</table>

### 1 · EL inspection

ELPV contains cell-level grayscale electroluminescence images from monocrystalline and polycrystalline technologies. Its four defect-probability annotation levels are mapped to a binary task: (p = 0, 1/3) → functional; (p = 2/3, 1) → defective.

- **Ordinary CV:** five outer folds stratified by technology and annotation level.
- **Grouped sensitivity:** consecutive ordered cell indices are divided into approximately 60-cell chunks within contiguous technology runs, giving 44 candidate groups. Training, validation and test groups are non-overlapping within each fold. Fold assignment balances group sizes and label composition. This tests sensitivity to a plausible dependence structure; true physical module membership is unavailable.
- **Crystal transfer:** for each seed, independently split each crystal technology (stratified 70/15/15). Train on the labeled source domain; CORAL and DANN receive only unlabeled target-training inputs. A labeled source-validation fold controls early stopping. Target-test images remain sealed until final evaluation. The target-trained reference is a separately supervised in-domain model on the target technology, reused from the opposite source-only run.

| Method | Role |
|:--|:--|
| Source-only | Direct transfer without domain alignment |
| Deep CORAL | Align source and target feature covariance |
| DANN | Learn domain-confusing features using a gradient-reversal layer and domain discriminator |
| Target-trained | Supervised reference, not an unsupervised adaptation method |

### 2 · IR inspection

Use the 10,000 anomalous patches from InfraredSolarModules under a fixed stratified 70/15/15 partition (7,000 / 1,500 / 1,500). Exclude the no-anomaly category: this is **diagnosis among anomalous patches**, not a healthy-versus-faulty screening system.

The native anomaly labels form four diagnostic groups: cell/crack, soiling/shading, bypass diode, and the offline/thermal-fault group. See the [explicit label mapping](docs/datasets.md).

Representations are formed from (G) (grayscale intensity divided by 255), (G_n) (per-image min–max normalized intensity), and (S) (normalized Sobel gradient magnitude calculated on (G_n)). The maps are computed at native resolution before resizing to 128×128 and channel stacking. Training-only channel standardization is applied for every representation.

<div align="center">
<img src="assets/sobel_examples.png" alt="Cracking and Diode-Multi native thermal examples showing raw, normalized, Sobel and composite representation" width="55%">
<br><sub>Cracking and Diode-Multi specimens: intensity, normalized intensity, Sobel magnitude and a three-channel composite. The gradient false-color map and composite colors aid interpretation; neither measures absolute temperature.</sub>
</div>

| Code in notebook | Network input | Comparison |
|:--|:--|:--|
| R0 | [G, G, G] | Raw grayscale triplicated |
| R1 | [Gn, Gn, Gn] | Per-image normalization |
| R2 | [Gn, S, Gn] | Sobel in middle channel |
| R3 | [S, S, S] | Gradient-only input |
| R4 | [Gn, Gn, S] | Sobel in third channel |

## Results

All tables show means ± sample standard deviation across three seeds unless noted. The complete prediction archives and machine-readable tables are in [results/](results/). A CPU-only audit recomputes the macro-F1 values directly from the saved held-out predictions.

### A · EL evaluation protocol

| Evaluation | Macro-F1 | ROC-AUC | Binary ECE ↓ |
|:--|--:|--:|--:|
| Ordinary CV | **0.8724 ± 0.0020** | 0.9375 | 0.0283 |
| Grouped sensitivity | 0.7731 ± 0.0076 | 0.8451 | 0.0669 |

<div align="center">
<img src="assets/el_protocol.png" alt="Macro F1 comparison between ordinary cell-level CV and ordering-derived grouped CV" width="59%">
</div>

The grouped protocol lowers the mean macro-F1 by **9.93 percentage points**. This is evidence of evaluation-protocol sensitivity, not proof of leakage between confirmed modules.

### B · Bidirectional EL domain transfer

<div align="center">
<img src="assets/el_transfer.png" alt="Bar chart of source-only, CORAL, DANN and supervised target-trained results for both crystal transfer directions" width="78%">
</div>

| Method | Mono → Poly | Poly → Mono |
|:--|--:|--:|
| Source-only | 0.2824 ± 0.0226 | 0.2535 ± 0.0000 |
| CORAL | **0.3024 ± 0.0289** | 0.2535 ± 0.0000 |
| DANN | 0.2326 ± 0.0116 | **0.3221 ± 0.0655** |
| Target-trained reference | 0.8830 ± 0.0173 | 0.8745 ± 0.0189 |

**Bold:** strongest unsupervised-transfer condition in each direction; target-trained references use target labels and are not comparable as unsupervised methods.

A particularly important finding is the poly→mono source-only condition. All target predictions are positive at a 0.5 threshold across the three seeds, yet mean ROC-AUC remains **0.7097**. DANN improves mean ROC-AUC to **0.7840** and reduces binary ECE from **0.6574** to **0.3225**, but macro-F1 remains substantially below the supervised reference. Ranking quality and fixed-threshold decisions therefore do not tell the same story.

Paired-bootstrap results, relative to source-only:

| Transfer | Adaptation | Δ macro-F1 | 95% interval |
|:--|:--|--:|:--|
| Mono → Poly | CORAL | +0.0198 | [0.0038, 0.0369] |
| Mono → Poly | DANN | −0.0493 | [−0.0694, −0.0309] |
| Poly → Mono | CORAL | 0.0000 | [0.0000, 0.0000] |
| Poly → Mono | DANN | +0.0683 | [0.0415, 0.0970] |

These intervals use matched held-out predictions, not repeated independent datasets; they do not capture all possible module dependence or training uncertainty.

### C · IR representation ablation

<table>
<tr>
<td width="54%" align="center"><img src="assets/ir_ablation.png" alt="Macro F1 for five infrared intensity and gradient representations" width="100%"><br><b>Representation ablation</b></td>
<td width="46%" align="center"><img src="assets/ir_confusion.png" alt="Row-normalized confusion matrix averaged across three seeds for raw intensity" width="100%"><br><b>Raw-intensity confusion matrix (%)</b></td>
</tr>
</table>

| Input representation | Macro-F1 |
|:--|--:|
| Raw intensity (R0) | **0.8610 ± 0.0035** |
| Normalized intensity (R1) | 0.8389 ± 0.0018 |
| Sobel-assisted, middle channel (R2) | 0.8505 ± 0.0057 |
| Sobel only (R3) | 0.7990 ± 0.0038 |
| Sobel-assisted, third channel (R4) | 0.8404 ± 0.0062 |

Raw intensity performs best **among the five evaluated representations**. Normalization decreases mean macro-F1 by 0.0222. Adding Sobel to normalized intensity recovers 0.0116 relative to normalization alone, but the paired 95% interval [−0.0007, 0.0245] includes zero. This does not establish a reliable improvement, and the experiment does not test adding Sobel to raw intensity.

The confusion matrix is row-normalized per seed and averaged across the three seeds. Cell/crack and soiling/shading show more confusion than bypass-diode anomalies.

## Reproduce

### Inspect final results on CPU (no dataset download or GPU)

```bash
git clone https://github.com/siamEEE/PV-Inspection-Robustness.git
cd PV-Inspection-Robustness
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
python scripts/analyze_results.py
```

This checks all 45 per-seed benchmark condition scores against the original saved metrics and generates clean Matplotlib figures, recomputed tables and an additional paired candidate-group bootstrap for CV under `outputs/analysis/`.

### Rerun training

The experiments were executed using Kaggle GPU notebooks; internet access is required for pretrained weights. Import the notebook, attach the corresponding dataset, enable a GPU, and run cells in sequence. Use a fresh output directory to prevent mixing training runs.

| Notebook | Dataset | Training count |
|:--|:--|--:|
| [01 · EL partition sensitivity](notebooks/01_el_partition_sensitivity.ipynb) | ELPV | 30 |
| [02 · EL crystal-domain transfer](notebooks/02_el_crystal_domain_transfer.ipynb) | ELPV | 18 |
| [03 · IR representation ablation](notebooks/03_ir_representation_ablation.ipynb) | InfraredSolarModules | 15 |
| [04 · EL dataset examples](notebooks/04_el_dataset_examples.ipynb) | ELPV (cloned automatically) | None |

The first notebook is a CV-only extraction from the original executed EL notebook; obsolete grouped transfer runs are excluded. The other two retain the executed training protocol with configurable input and output roots. GPU retraining was not performed when packaging this repository; software versions, hardware and numerical nondeterminism can affect retrained results.

For dataset setup, hyperparameters, class mapping, evidence and limitations, see the [reproducibility guide](docs/reproducibility.md) and [dataset documentation](docs/datasets.md).

## Repository structure

```text
PV-Inspection-Robustness/
├── assets/                      # Dataset examples, methods and result figures
├── notebooks/                   # Executable training and visualization notebooks
├── scripts/
│   ├── analyze_results.py       # CPU metric audit, bootstrap & Python plots
│   └── thermal_examples.py      # Original thermal specimens and Sobel maps
├── results/
│   ├── el_cv/                   # 30 fold-training records
│   ├── el_domain/               # Corrected crystal-domain results
│   └── ir/                      # Five-representation IR evidence
├── docs/
│   ├── datasets.md
│   ├── reproducibility.md
│   └── references.bib
├── requirements-analysis.txt
└── requirements.txt
```

## References and acknowledgement

This study builds on the public [ELPV dataset](https://github.com/zae-bayern/elpv-dataset), [InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules), [ConvNeXt](https://doi.org/10.1109/CVPR52688.2022.01167), [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html), [Deep CORAL](https://doi.org/10.1007/978-3-319-49409-8_35), [DANN](https://jmlr.org/papers/v17/15-239.html) and [calibration evaluation](https://proceedings.mlr.press/v70/guo17a.html). The complete working bibliography is available as [BibTeX](docs/references.bib).

**Research status:** Completed benchmark experiments; conference manuscript in preparation. No acceptance, publication, state-of-the-art, or deployment claim is made. This repository is maintained by [@siamEEE](https://github.com/siamEEE). Dataset authors are credited separately; repository maintenance does not imply sole authorship of a future paper.

Dataset samples retain their upstream licensing and attribution. The full datasets and pretrained model weights are not redistributed here. Project code licensing is intentionally left unselected pending the maintainer's decision.

