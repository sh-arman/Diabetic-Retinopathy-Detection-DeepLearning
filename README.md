# Diabetic Retinopathy Detection

**Project:** A hybrid approach to diabetic retinopathy detection: a leakage-controlled comparison of a custom convolutional neural network and four transfer-learning models
**Author:** Shajedul Hasan Arman, Department of Computer Science, University of Central Florida

This repository holds the code, data links, data splits, saved results and figures of the project. It detects diabetic retinopathy (DR, grades 1–4) versus no DR (grade 0) in retinal photographs from APTOS 2019. It compares a CNN trained from scratch with four ImageNet-pretrained networks (VGG16, InceptionV3, MobileNetV2, ResNet50).

---

## 1. Repository contents

```
Diabetic-Retinopathy-Detection-ML/
├── requirements.txt             Python packages needed to run the code
├── diabetic.ipynb               main notebook: all analysis, with every output and figure kept
├── ml_pipeline/
│   ├── guard.py                 helper module imported by the notebook (profile, safe split, one-time test)
│   ├── PIPELINE.md              experiment log: every step, decision, figure note and test-set use
│   ├── data_profile.json        automatic profile of the image table (written by Cell 3)
│   └── figures/                 29 figures saved by the notebook (listed in section 6)
├── splits/
│   ├── train.csv                2,463 training photos   (path, grade, grade_name, label)
│   ├── val.csv                    529 validation photos
│   └── test.csv                   529 test photos
├── models/                      saved results (trained weights are not included, see section 5)
│   ├── cutoffs.json             decision cutoff per model, chosen on validation and locked before testing
│   ├── validation_comparison.csv  validation scores at cutoff 0.5 for all models and baselines
│   ├── test_results.csv         test scores of the five locked models at their cutoffs
│   ├── results_table_for_slides.csv  per-class precision, recall and F1 on the test set
│   ├── <model>_history.csv      loss, AUC and recall per training epoch
│   ├── <model>_val_probs.npy    predicted chance of DR for each validation photo
│   └── <model>_test_probs.npy   predicted chance of DR for each test photo
├── report_figures/
│   ├── make_report_figures.py   redraws Figures 1–5 of the report at print size
│   └── fig1.png … fig5.png      the five figures used in the final report
└── data/
    └── README.txt               where to download the images (section 2)
```

## 2. Data

The image data are public and are **not** included because of their size (about 440 MB).

| What | Link |
|---|---|
| Original dataset: APTOS 2019 Blindness Detection (3,662 graded fundus photographs) | https://www.kaggle.com/competitions/aptos2019-blindness-detection |
| Copy used here: the same photos resized to 224 × 224 and Gaussian-filtered | https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered |

Download the second link (a free Kaggle account is needed) and unzip it so that the folder looks like this:

```
data/
├── train.csv              id_code, diagnosis (grade 0–4)
├── No_DR/                 1,805 .png files
├── Mild/                    370
├── Moderate/                999
├── Severe/                  193
└── Proliferate_DR/          295
```

The files in `splits/` list exactly which photos went into training, validation and test after cleaning, so the same split can be checked or reused without re-running the cleaning step.

**Cleaning applied in the notebook (Cells 5 and 7):** a 64-bit perceptual hash was computed for every photo. 268 photos fell into 131 groups of identical hashes (137 extra copies). In 4 groups the copies had contradictory labels (Mild versus No DR); all copies of those 4 photos were removed, and one copy of every other group was kept. Result: 3,521 unique photos (1,792 No DR, 1,729 DR), split 70/15/15 with the same grade mix in each part.

## 3. Set-up

Tested on a MacBook with Apple silicon, CPU only, Python 3.13.12 and TensorFlow 2.21.0. No GPU is needed.

```bash
git clone https://github.com/sh-arman/Diabetic-Retinopathy-Detection-ML.git
cd Diabetic-Retinopathy-Detection-ML
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `diabetic.ipynb` in Jupyter or VS Code, choose the `.venv` kernel, and run the cells from top to bottom. The notebook must be run from this folder, because it uses relative paths (`data/`, `splits/`, `models/`, `ml_pipeline/`).

The first run downloads the ImageNet weights of the four pretrained networks from Google (about 250 MB in total). If a Mac shows `SSL: CERTIFICATE_VERIFY_FAILED` during that download, run Cell 10b first.

## 4. What each notebook cell does

| Cell | Purpose | Main outputs |
|---|---|---|
| 1 | Imports, random seed (42), image size, batch size | – |
| 2 | Table of all 3,662 photos with path, grade and binary label | – |
| 3 | Data profile and class counts | `data_profile.json`, figures 01–02 |
| 4 | Four random photos per grade | `02_sample_images.png` |
| 5 | Image size, brightness and duplicate check (perceptual hash) | `02_brightness_per_grade.png`, `02_duplicate_conflicts.png` |
| Problem definition | Text cell: target, metric, split, baselines, models, limits | – |
| 7 | Remove duplicate copies and conflicting-label photos | `04_cleaning_before_after.png` |
| 8 | Stratified 70/15/15 split; test set fingerprinted and locked | `splits/*.csv`, `06_split_grade_mix.png` |
| 9 | Image loading, per-model input scaling, augmentation layers | – |
| 10 | Shows what augmentation does | `07_augmentation_examples.png` |
| 10b | Fixes a Mac SSL error when downloading ImageNet weights | – |
| 11 | Baselines: always No DR, always DR, frozen MobileNetV2 features + logistic regression | `09_baselines.png` |
| 12 | Model builders and training helpers (no training) | – |
| 13 | Timing test to estimate training time on this computer | `10_speed_test.png` |
| 14–18 | Train Custom CNN, MobileNetV2, ResNet50, InceptionV3, VGG16 | `models/*.keras`, `*_history.csv`, `*_val_probs.npy`, figures 10_* |
| 19–22 | Validation comparison, confusion matrices, ROC and PR curves, recall per grade | figures 12_* |
| 23 | Choose each model's decision cutoff on validation and lock it | `models/cutoffs.json`, `11_cutoff_choice.png` |
| 24 | Error analysis and Grad-CAM heatmaps of the final model (VGG16), on validation | figures 13_* |
| 25 | **Final test:** each locked model is scored once on the 529 test photos | `models/test_results.csv`, `*_test_probs.npy` |
| 26–27 | Test confusion matrices, validation versus test F1, recall per grade | figures 14_*, `results_table_for_slides.csv` |
| 28 | McNemar tests and bootstrap 95% confidence intervals | `14_test_f1_confidence.png` |
| 29 | Final summary, read from the saved results | – |

**Training time on the Apple-silicon CPU:** Custom CNN 10.5 min, MobileNetV2 4.2 min, ResNet50 14.1 min, InceptionV3 8.8 min, VGG16 31.4 min (about 69 min in total).

**Test-set rule:** the test photos can only be read through `guard.final_test`, which checks the test fingerprint and logs every use in `ml_pipeline/PIPELINE.md`. The model choice (VGG16) and all five cutoffs were fixed on validation before Cell 25 ran. To repeat the whole study from scratch, run all cells in order; Cell 8 creates a new locked test set.

## 5. Trained models

The five trained networks (`models/*.keras`, about 490 MB together; VGG16 alone is 93 MB) are not included because of their size. Cells 14–18 recreate them. Every result in the report can be checked without them: the saved predictions (`*_val_probs.npy`, `*_test_probs.npy`), the locked cutoffs and the split files are enough to recompute all scores, tables and confusion matrices.

Results may differ slightly from the report after re-training, because TensorFlow training on CPU is not fully deterministic even with a fixed seed.

## 6. Figures

**Report figures** (`report_figures/`), drawn by `make_report_figures.py` from the saved results:

| File | Report figure |
|---|---|
| fig1.png | Figure 1: photographs per grade and per binary label |
| fig2.png | Figure 2: the four photographs saved twice with contradictory labels |
| fig3.png | Figure 3: validation F1-score and AUC-ROC of all models and baselines |
| fig4.png | Figure 4: test confusion matrices of the five locked models |
| fig5.png | Figure 5: Grad-CAM heatmaps of the final VGG16 model |

To redraw them, run `python report_figures/make_report_figures.py` from this folder (it needs `data/train.csv` for Figure 1).

**Additional figures** (`ml_pipeline/figures/`), saved by the notebook. The number at the start of each name is the pipeline step; `PIPELINE.md` holds a one-line explanation of each.

| Step | Files |
|---|---|
| Data inspection and EDA | 01_missingness, 02_target_balance, 02_distributions, 02_correlations, 02_class_counts, 02_sample_images, 02_brightness_per_grade, 02_duplicate_conflicts |
| Cleaning and split | 04_cleaning_before_after, 06_split_grade_mix |
| Augmentation | 07_augmentation_examples |
| Baselines | 09_baselines |
| Training | 10_speed_test, 10_custom_cnn_training, 10_mobilenetv2_training, 10_resnet50_training, 10_inceptionv3_training, 10_vgg16_training |
| Cutoff choice | 11_cutoff_choice |
| Validation evaluation | 12_model_comparison, 12_confusion_matrices, 12_roc_pr_curves, 12_recall_per_grade |
| Error analysis | 13_confidence_histogram, 13_gradcam_examples |
| Final test | 14_test_confusion_matrices, 14_val_vs_test_f1, 14_test_recall_per_grade, 14_test_f1_confidence |

## 7. Main results (test set, 529 photos: 260 DR, 269 No DR)

| Model | Cutoff | F1 (%) [95% CI] | Recall (%) | Specificity (%) | AUC-ROC (%) | Missed DR |
|---|---|---|---|---|---|---|
| ResNet50 | 0.47 | 97.1 [95.7–98.5] | 96.5 | 97.8 | 99.2 | 9 |
| InceptionV3 | 0.54 | 96.1 [94.4–97.6] | 95.0 | 97.4 | 98.8 | 13 |
| **VGG16 (final model)** | 0.44 | 95.7 [94.0–97.3] | 94.2 | 97.4 | 99.0 | 15 |
| MobileNetV2 | 0.39 | 95.6 [93.6–97.2] | 95.0 | 96.3 | 98.3 | 13 |
| Custom CNN | 0.77 | 89.3 [86.3–92.1] | 83.5 | 96.7 | 95.5 | 43 |

- Every pretrained model beat the custom CNN (McNemar P < 0.00001 for each comparison).
- ResNet50 and VGG16 were statistically tied (P = 0.12).
- Mild DR was the hardest grade: 88–90% of mild cases were caught by the pretrained models, against 100% of severe and proliferative cases.

**Leakage checks:** no validation or test photo has an exact-hash copy in the training set. 96 validation photos have a similar-looking training photo (hash distance ≤ 4 bits), and ResNet50 was not more accurate on them (96.9%) than on the other 433 (97.7%).

## 8. Code notes

- All code is in `diabetic.ipynb`, `ml_pipeline/guard.py` and `report_figures/make_report_figures.py`. Each notebook cell starts with a comment giving its number and purpose, and the main steps inside each cell are commented. Functions have docstrings.
- `ml_pipeline/guard.py` is a general helper module. The notebook uses four of its functions: `profile` (data profile), `fig` (save a figure and log its explanation), `split` (stratified split with overlap check and a locked test set) and `final_test` (the single, logged use of the test set).
- Random seed 42 is used for Python, NumPy, TensorFlow, the split and the bootstrap.

## 9. References for data and tools

- Asia Pacific Tele-Ophthalmology Society. APTOS 2019 Blindness Detection. Kaggle, 2019.
- Rath SR. Diabetic Retinopathy 224x224 Gaussian Filtered. Kaggle dataset.
- TensorFlow 2.21 and Keras; scikit-learn; SciPy; ImageHash; pandas; NumPy; Matplotlib; seaborn.
