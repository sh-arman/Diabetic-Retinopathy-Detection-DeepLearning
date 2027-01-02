# Diabetic Retinopathy Detection

**Project:** A hybrid approach to diabetic retinopathy detection: a leakage-controlled comparison of a custom convolutional neural network and four transfer-learning models
**Author:** Shajedul Hasan Arman, Department of Computer Science, University of Central Florida

This repository holds the code (one notebook), data links, data splits, saved results and figures of the project. It detects diabetic retinopathy (DR, grades 1–4) versus no DR (grade 0) in retinal photographs from APTOS 2019. It compares a CNN trained from scratch with four ImageNet-pretrained networks (VGG16, InceptionV3, MobileNetV2, ResNet50).

> **Not for clinical use.** The scores on APTOS 2019 are high, but the models failed on photographs from two other datasets (IDRiD and Messidor-2). Part of the APTOS score may come from the size and outline of the photographs instead of signs of disease. See [section 6](#6-external-tests-the-models-do-not-generalize).

---

## 1. Repository contents

```
Diabetic-Retinopathy-Detection-DeepLearning/
├── notebook.ipynb            the complete study: all code, with its outputs
├── requirements.txt          Python packages
├── REFACTORING_REPORT.md     what changed when the code was merged into one notebook
├── data/                     photographs (not included, see section 2)
├── models/                   trained weights (not included, about 980 MB, see section 4)
│   ├── original/             five networks of the main study
│   └── standardized/         five networks retrained on standardized photographs
├── results/                  verified results behind the paper; the notebook only reads them
│   ├── splits/               training, validation and test photographs
│   ├── original/             cutoffs, scores, predictions and training histories of the main study
│   ├── duplicate_test/       predictions and results of the duplicate experiment
│   ├── external/             IDRiD and Messidor-2, original networks
│   ├── standardized/         APTOS test, IDRiD and Messidor-2, retrained networks
│   └── experiment_log.md     log of every step and decision of the main study
├── figures/                  figures of the paper
└── output/                   made by the notebook when it runs (not included)
```

## 2. Data

The photographs are public but not included. **The notebook reads them from these exact places:**

| Dataset | Put it here | Source |
|---|---|---|
| APTOS 2019, 224 × 224, Gaussian-filtered (3,662 photographs) | `data/train.csv` and the folders `data/No_DR`, `data/Mild`, `data/Moderate`, `data/Severe`, `data/Proliferate_DR` | https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-gaussian-filtered |
| APTOS 2019, original photographs (the same 3,662) | `data/dataset/`: `train_1.csv`, `valid.csv`, `test.csv`, and `train_images/train_images/`, `val_images/val_images/`, `test_images/test_images/` | A Kaggle copy that divides the competition's training photographs into three folders. Original: https://www.kaggle.com/competitions/aptos2019-blindness-detection |
| IDRiD, disease grading (516 photographs, CC BY 4.0) | `data/idrid/B. Disease Grading/` | https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid or https://zenodo.org/records/17219542 |
| Messidor-2 (1,748 photographs, on request) | `data/messidor2/photos/IMAGES/` and `data/messidor2/messidor-2.csv` | https://www.adcis.net/en/third-party/messidor2/ |
| Messidor-2 grades | `data/messidor2/grades/messidor_data.csv` | https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades |

Messidor-2 photographs may not be redistributed. Do not upload them to a public place or share a Google Drive folder that holds them.

**Cleaning:** 268 photographs fell into 131 groups with identical 64-bit perceptual hashes (137 extra copies). In 4 groups the copies had contradictory labels; all copies of those photographs were removed, and one copy of every other group was kept. Result: 3,521 photographs (1,792 no DR, 1,729 DR), split 70/15/15 with the same grade mix in each part.

## 3. Run the notebook

Tested on a MacBook with Apple silicon and 16 GB of memory, CPU only, Python 3.13.12 and TensorFlow 2.21.0.

```bash
git clone https://github.com/sh-arman/Diabetic-Retinopathy-Detection-DeepLearning.git
cd Diabetic-Retinopathy-Detection-DeepLearning
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**VS Code:** open this folder, open `notebook.ipynb`, choose the `.venv` kernel and press **Run All**.

**Google Colab:** upload this folder to Google Drive as `MyDrive/DR Project`, open `notebook.ipynb` from there and run all cells. If the folder has another name, correct the path in Cell 1. Colab was not tested. It uses its own package versions, so results can differ slightly.

With the default settings, the notebook loads the trained networks and repeats every evaluation (about 22 minutes the first time). New results go to `output/`, and the files in `results/` and `figures/` are never changed. The last cell compares the new results with the verified ones.

## 4. Train the networks again

The weights are not on GitHub because of their size. Without them, set `trainMain = True` and `trainStandardized = True` in Cell 2.

| Setting in Cell 2 | What it trains | Time on an Apple-silicon CPU |
|---|---|---|
| `trainMain` | five networks of the main study | about 70 min |
| `trainStandardized` | five networks on standardized photographs | about 2.7 h |
| `trainDuplicates` | 20 MobileNetV2 trainings of the duplicate experiment | a few hours |
| `runFrozen` | frozen-feature models of the duplicate experiment | not timed |
| `quickTest` | with the settings above: a tiny version that only checks the code | |

Finished networks are kept, so training can be stopped and started again. Retrained networks give slightly different scores, because TensorFlow training is not fully deterministic.

## 5. Internal results (APTOS 2019 test set, 529 photos: 260 DR, 269 No DR)

| Model | Cutoff | F1 (%) [95% CI] | Recall (%) | Specificity (%) | AUC-ROC (%) | Missed DR |
|---|---|---|---|---|---|---|
| ResNet50 | 0.47 | 97.1 [95.7–98.5] | 96.5 | 97.8 | 99.2 | 9 |
| InceptionV3 | 0.54 | 96.1 [94.4–97.6] | 95.0 | 97.4 | 98.8 | 13 |
| **VGG16 (final model)** | 0.44 | 95.7 [94.0–97.3] | 94.2 | 97.4 | 99.0 | 15 |
| MobileNetV2 | 0.39 | 95.6 [93.6–97.2] | 95.0 | 96.3 | 98.3 | 13 |
| Custom CNN | 0.77 | 89.3 [86.3–92.1] | 83.5 | 96.7 | 95.5 | 43 |

These scores describe APTOS 2019 only. They did not hold on other datasets (section 6).

- Every pretrained model beat the custom CNN (McNemar P < 0.00001 for each comparison).
- ResNet50 and VGG16 did not differ significantly (P = 0.12).
- Mild DR was the hardest grade: 88–90% of mild cases were caught by the pretrained models, against 100% of severe and proliferative cases.

**Leakage checks:** no validation or test photo has an exact-hash copy in the training set. 96 validation photos have a similar-looking training photo (hash distance ≤ 4 bits), and ResNet50 was not clearly more accurate on them: 96.9% against 97.7% on the other 433 at cutoff 0.5, and 97.9% against 97.5% at its locked cutoff.

## 6. External tests: the models do not generalize

The saved models were tested on IDRiD (516 photos) and Messidor-2 (1,744 photos). They were then retrained after every photo had been given the same outline and scale ("standardized").

**AUC-ROC (%), where 50 is guessing**

| Model | APTOS test | IDRiD, original | IDRiD, standardized | Messidor-2, original | Messidor-2, standardized |
|---|---|---|---|---|---|
| ResNet50 | 99.2 | 75.8 | 91.9 | 48.6 | 71.7 |
| InceptionV3 | 98.8 | 73.3 | 90.3 | 49.7 | 63.9 |
| VGG16 | 99.0 | 86.2 | 91.7 | 45.1 | 66.8 |
| MobileNetV2 | 98.3 | 76.0 | 89.7 | 45.2 | 63.7 |
| Custom CNN | 95.5 | 76.2 | 74.7 | 36.2 | 52.2 |

**Sensitivity / specificity (%) of the standardized models**

| Model | IDRiD | Messidor-2 |
|---|---|---|
| ResNet50 | 93.1 / 63.1 | 42.8 / 87.2 |
| InceptionV3 | 87.6 / 74.4 | 32.2 / 85.7 |
| VGG16 | 87.4 / 74.4 | 32.3 / 90.2 |
| MobileNetV2 | 86.2 / 71.4 | 29.8 / 86.5 |
| Custom CNN | 81.6 / 51.2 | 56.4 / 44.8 |

- **The original models failed.** On IDRiD they flagged at least 97% of healthy eyes as DR. On Messidor-2, four of the five missed at least 83% of DR cases.
- **The dataset contains a shortcut.** On APTOS validation photos, the size of the original photo alone predicts DR with 88.8% accuracy, and the outline of the retina alone with 90.4–91.7%. Tymchenko et al. (2020, https://doi.org/10.5220/0008970805010509) had already noted that image properties correlate with disease stage in APTOS 2019.
- **Standardizing helped, but not enough.** On Messidor-2 the four ImageNet-pretrained models still missed 57–70% of DR cases.
- **Duplicates did not explain the high scores.** Leaving duplicates across the train–test split did not measurably change the accuracy of fine-tuned MobileNetV2.

IDRiD influenced the design of the standardization, so Messidor-2 is the fairer test. It was scored once. Retraining used one random seed. Confidence intervals and predictions are in `results/`.

## 7. References for data and tools

- Asia Pacific Tele-Ophthalmology Society. APTOS 2019 Blindness Detection. Kaggle, 2019.
- Rath SR. Diabetic Retinopathy 224x224 Gaussian Filtered. Kaggle dataset.
- Porwal P et al. Indian Diabetic Retinopathy Image Dataset (IDRiD). Data 2018; 3: 25. https://doi.org/10.3390/data3030025
- Messidor-2: kindly provided by the Messidor program partners (see https://www.adcis.net/en/third-party/messidor/). Decencière et al. 2014, https://doi.org/10.5566/ias.1155; Abràmoff et al. 2013, https://doi.org/10.1001/jamaophthalmol.2013.1743
- Messidor-2 grades: Krause et al. 2018, https://doi.org/10.1016/j.ophtha.2018.01.034
- TensorFlow 2.21 and Keras; scikit-learn; SciPy; ImageHash; pandas; NumPy; Matplotlib; seaborn.
