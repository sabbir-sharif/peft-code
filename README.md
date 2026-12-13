# Parameter-Efficient Adaptation of DINOv2-Small for Dental Radiograph Classification

This repository contains the code notebooks and patient-level data split files for a study of parameter-efficient adaptation of vision models to dental radiograph classification.

**Manuscript:** *Parameter-Efficient Adaptation of DINOv2-Small for Dental Radiograph Classification: A Comparative Study of Fine-Tuning Strategies, Data Efficiency, and Interpretability*

**Authors:** Sabbir Sharif, Fateha Hossain Anushka, and MD Sazzadur Ahamed
**Status:** Submitted to a journal for peer review. A journal citation, DOI, and publication link are not yet available.

The experiments compare adaptation strategies for DINOv2-Small on four-class, single-tooth periapical radiographs from DentIRO. All primary splits are grouped by patient. The evaluation includes per-class performance, data-efficiency experiments, patient-level statistical comparisons, probability calibration, and Grad-CAM visualizations.

## Study at a glance

The study evaluates:

- DINOv2-Small with a frozen linear-probe head, shallow visual prompt tuning (VPT), LoRA on attention layers, LoRA on attention and MLP layers, bottleneck adapters, and full fine-tuning.
- A fully fine-tuned ResNet-50 baseline.
- Frozen-feature linear probes using RAD-DINO and BiomedCLIP.
- Training with the full training set and, for selected methods, class-stratified 50% and 20% subsets.

The four classes are **Caries**, **Crowned**, **Root Canal**, and **Healthy**. The primary reported metric is balanced accuracy.

### Main reported findings

With the full training set, mean balanced accuracy across three seeds was 0.9893 for fully fine-tuned DINOv2-Small, 0.9877 for bottleneck adapters, 0.9881 for LoRA on attention and MLP layers, 0.9857 for attention-only LoRA, and 0.9849 for ResNet-50. The adapter and LoRA configurations trained 2.63%, 5.15%, and 2.04% of the parameters, respectively. Patient-level comparisons did not detect a statistically significant balanced-accuracy difference among these five leading methods.

At 20% of the training data, mean balanced accuracy declined by 3.4–4.3 percentage points across the four methods evaluated at that fraction. See the manuscript for the complete results, uncertainty estimates, and interpretation.

## Repository contents

| Path | Description |
|---|---|
| `data_split/train_split.csv`, `val_split.csv`, `test_split.csv` | Fixed patient-level training, validation, and test partitions |
| `data_split/train_split_50pct.csv`, `train_split_20pct.csv` | Class-stratified subsets of the training partition for data-efficiency experiments |
| `notebooks/patient_level_split.ipynb` | Creates and verifies a patient-level 60/20/20 split |
| `notebooks/stratified_data_subsampling.ipynb` | Creates the 50% and 20% training subsets |
| `notebooks/dinov2_*.ipynb` | DINOv2-Small linear probe, VPT, LoRA, adapter, and full fine-tuning experiments |
| `notebooks/resnet50_baseline*.ipynb` | ResNet-50 baseline experiments |
| `notebooks/raddino_linear_probe.ipynb`, `biomedclip_linear_probe.ipynb` | RAD-DINO and BiomedCLIP frozen-feature probes |
| `notebooks/patient_level_comparison_all_models_with_fullft_reduced.ipynb` | Patient-level paired comparisons and bootstrap analysis |
| `notebooks/calibration_analysis_addendum.ipynb` | Calibration analysis, including per-seed and equal-frequency-bin ECE |
| `notebooks/gradcam_ensemble_readable.ipynb` | Ensemble-level Grad-CAM visualizations |

Training outputs, model checkpoints, and DentIRO images are not stored in this repository. The notebooks save experiment outputs to the configured DentIRO working directory.

## Data

The experiments use the **DentIRO** dataset: 5,300 single-tooth periapical radiographs from 3,243 patients. The dataset is available from its [Figshare record](https://doi.org/10.6084/m9.figshare.32086377.v1). Please follow the dataset record's access and usage terms. The images are not redistributed here.

The split CSVs are included to support consistent evaluation. The patient-level split is random, uses seed 42, and is not stratified by class:

| Partition | Images | Patients |
|---|---:|---:|
| Training | 3,200 | 1,945 |
| Validation | 1,074 | 649 |
| Test | 1,026 | 649 |

All images belonging to a patient are assigned to one partition. The reduced training CSVs are class-stratified subsets sampled with seed 2025; the validation and test sets remain unchanged.

### Prepare the data for the notebooks

The notebooks were written for Google Colab and use `/content/drive/MyDrive/DentIRO` as the default `BASE_DIR`. Mount Google Drive in Colab and arrange the dataset and split files as follows, or update `BASE_DIR` and the image-folder paths in the notebook configuration cells:

```text
DentIRO/
├── Caries/
├── Crowned/
├── Root Canal/
├── Healthy/
├── train_split.csv
├── val_split.csv
├── test_split.csv
├── train_split_50pct.csv
└── train_split_20pct.csv
```

Copy the corresponding CSVs from this repository's `data_split/` directory into `DentIRO/`. The notebooks use the CSV `filename` and `class_label` columns to locate and label images. Check that each filename resolves within the configured class folders before training.

The split-generation notebook is provided for transparency. For reproducing the reported experiments, use the committed CSVs rather than regenerating them.

## Experimental protocol

The following summarizes the shared training setup described in the manuscript and notebooks. Method-specific details are in each notebook.

| Setting | Configuration |
|---|---|
| Input | 224 × 224 pixels; grayscale radiographs converted to RGB; ImageNet normalization |
| Training augmentation | Random horizontal flip and rotation up to 10° |
| Loss | Class-weighted cross-entropy with label smoothing of 0.1 |
| Optimizer | AdamW; batch size 32; weight decay 0.01 |
| Schedule | Linear warm-up for 10% of steps, then cosine decay |
| Training limit | Up to 30 epochs; early stopping on validation macro-F1 with patience 7 |
| Seeds | 42, 123, and 2024 |
| DINOv2-Small | DINOv2 ViT-S/14 pretrained weights |
| ResNet-50 | ImageNet-1K V2 pretrained weights |

For LoRA, the notebooks use rank 16, alpha 32, and dropout 0.1. The adapter notebook uses a 64-dimensional bottleneck. The VPT-Shallow notebook uses 10 prompt tokens. Learning rates and other method-specific settings are recorded in the training notebooks.

The original experiments were run in Google Colab with a T4 GPU (16 GB). The notebooks install or import their dependencies in their setup cells. The recorded package versions were Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, torchao 0.18.0, PEFT 0.21.2, scikit-learn 1.6.1, NumPy 2.1.3, SciPy 1.16.3, and pandas 2.2.3. Small numerical differences may occur across hardware, package versions, and nondeterministic GPU operations.

## Reproducing the analyses

Run the notebooks in Google Colab after preparing the data paths above.

1. Use the committed split CSVs. Run `patient_level_split.ipynb` only to inspect how the split was generated or to create a separate split for another experiment.
2. Run the training notebook for each method and seed. The reduced-data notebooks use the matching 50% or 20% training CSV.
3. Run `patient_level_comparison_all_models_with_fullft_reduced.ipynb` after the model notebooks have produced their prediction files.
4. Run `calibration_analysis_addendum.ipynb` for the reported calibration analyses.
5. Run `gradcam_ensemble_readable.ipynb` for ensemble Grad-CAM visualizations.

The statistical notebook uses patient-level paired bootstrap resampling and Holm correction for multiple comparisons. Bootstrap intervals quantify test-set sampling variability; they do not capture variability across training seeds. The study uses one fixed train/validation/test partition and one dataset, so the findings should be interpreted within that scope.

## Citation

The manuscript has been submitted for journal review. Until publication details are available, cite it using the author list and title above, and use the repository URL when referring to the code. The citation information will be updated when a journal version or DOI is available.

## License and intended use

No software license file is currently included in this repository. Contact the authors regarding reuse of the code. DentIRO images remain subject to the dataset provider's terms.

This repository is for research and reproducibility. The models and visualizations are not validated for clinical diagnosis or treatment decisions.
