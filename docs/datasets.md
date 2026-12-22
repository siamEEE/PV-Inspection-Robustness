# Dataset access, mapping and image credits

## Electroluminescence (ELPV)

- Official source: https://github.com/zae-bayern/elpv-dataset
- Dataset citation: Buerhop-Lutz et al., *A Benchmark for Visual Identification of Defective Solar Cells in Electroluminescence Imagery* (2018), DOI: 10.4229/35thEUPVSEC20182018-5CV.3.15; Deitsch et al., *Automatic Classification of Defective Photovoltaic Module Cells in Electroluminescence Images* (2019), DOI: 10.1016/j.solener.2019.02.067.
- Access: clone the official repository (its current data folder is `src/elpv_dataset/data`), or attach a Kaggle dataset containing the same 2,624 images and `labels.csv`. The notebook recursively locates and verifies the release using its label counts.
- Native annotations: 0, 1/3, 2/3, 1. Functional is p < 0.5; defective is p ≥ 0.5. These thresholds define this study's binary classification task, not a universal field diagnostic rule.

| Technology | p=0 | p=1/3 | p=2/3 | p=1 | Total |
|---|---:|---:|---:|---:|---:|
| Mono | 588 | 117 | 56 | 313 | 1074 |
| Poly | 920 | 178 | 50 | 402 | 1550 |
| Total | 1508 | 295 | 106 | 715 | 2624 |

**Image attribution:** `assets/el_samples.png` is a labeled grid assembled from ELPV images and resized for the repository. Credit: the ELPV dataset contributors (Buerhop-Lutz, Deitsch and collaborators). The images and this adapted grid are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the original dataset README for further credit and its separate Apache-2.0 source-code license. This does not license the new project code.

## InfraredSolarModules

- Official source: https://github.com/RaptorMaps/InfraredSolarModules
- Dataset citation: Millendorf, Obropta and Vadhavkar, *Infrared Solar Module Dataset for Anomaly Detection*, ICLR AI for Earth Sciences Workshop (2020).
- Kaggle input: https://www.kaggle.com/datasets/marcosgabriel/infrared-solar-modules
- Attach the extracted dataset containing `module_metadata.json` and original images. The notebook verifies all 12 native categories and approximately 20,000 entries.
- Only the 10,000 anomaly-labeled patches are used. No-Anomaly is excluded. The classification manifest retains the native class, merged class, sample ID and fixed train/validation/test partition.

| Merged label | Native classes | Samples |
|---|---|---:|
| cell_crack | Cell, Cell-Multi, Cracking | 4105 |
| soiling_shading | Soiling, Shadowing, Vegetation | 2899 |
| bypass_diode | Diode, Diode-Multi | 1674 |
| offline_fault | Hot-Spot, Hot-Spot-Multi, Offline-Module | 1322 |
| **Total** | | **10000** |

Counts are derived from the archived split manifest. The merged labels are study-defined diagnostic groups, not a claim that the native classes share identical physical causes.

**Image attribution:** `assets/ir_samples.png` and `assets/sobel_examples.png` are adapted image panels using native InfraredSolarModules patches, with false color and, for the latter, min–max normalization, Sobel and a stacked-channel composite. Credit: Raptor Maps, Inc. (2020). See [upstream MIT license](https://github.com/RaptorMaps/InfraredSolarModules/blob/master/LICENSE). A copy of the upstream license notice is provided in [IR_DATASET_LICENSE.txt](IR_DATASET_LICENSE.txt). Color indicates image intensity or gradient magnitude, not measured temperature.

## Data distribution

This repository provides illustrative image panels and experiment-derived manifests/metrics/predictions; it does not mirror the complete upstream datasets. Download the original datasets from their maintainers and comply with their respective licenses. The archived manifests use dataset-relative image paths rather than the original execution environment's absolute paths.
