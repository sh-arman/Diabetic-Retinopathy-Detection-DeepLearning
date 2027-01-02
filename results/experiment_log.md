# ML Pipeline — Diabetic Retinopathy Detection (CAP 6545 final project)

Main notebook: `diabetic.ipynb` (Jupyter). Framework: TensorFlow/Keras.
Dataset: APTOS 2019, Gaussian-filtered 224x224 (Kaggle: sovitrath/diabetic-retinopathy-224x224-gaussian-filtered)
Expected location: `data/` (class folders No_DR, Mild, Moderate, Severe, Proliferate_DR + train.csv)
Task (draft, confirm at Gate A): binary DR (grades 1-4) vs No DR (grade 0); positive class = DR

## Status
| # | Step | Status | Result |
|---|------|--------|--------|
| 1 | Data inspection (manifest + profile) | done | dataset in data/: 5 class folders, 3,662 PNG 224x224 RGB, train.csv matches folders (0 missing) |
| 2 | EDA | done | all 224x224; brightness ~135 every grade; 268 imgs in 131 exact-phash dup groups (137 extra copies), 4 groups with conflicting DR/No DR label |
| 3 | Problem contract | done (awaiting Gate A) | binary DR vs No DR from pixels only; F1(DR) on val selects models; threshold on val; 70/15/15 stratified by grade |
| A | GATE A | approved-gate | 2026-11-29: remove 137 dup copies + 4 conflicting-label photos; contract approved |
| 4 | Cleaning (exact-phash duplicates) | done | 3,662 -> 3,654 (drop 4 conflicting-label photos, 8 copies) -> 3,521 (keep 1 per dup group); No DR 1,792 / DR 1,729 |
| 5 | Data engineering (binary label, keep 5-grade label for error analysis) | done | columns path, grade, grade_name, label |
| 6 | Split 70/15/15 stratified, after dedupe | done | guard.split stratified by grade, seed 42: train 2,463 / val 529 / test 529; saved splits/*.csv; test frozen |
| 7 | Feature engineering (augmentation, train only) | done | RandomFlip horizontal, RandomRotation 0.1, RandomZoom 0.1 as first model layers (active in training only); moved out of tf.data after a 6 h freeze on the Mac |
| 8 | Preprocessing (per-architecture preprocess_input) | done | custom CNN /255; VGG16 + ResNet50 caffe mean-subtract; InceptionV3 + MobileNetV2 [-1,1] |
| B | GATE B | approved-gate | 2026-11-29: train baselines + custom CNN + 4 pretrained CNNs on CPU |
| 9 | Baseline (majority class + custom CNN) | done | always No DR F1 0; always DR F1 ~0.66; frozen MobileNetV2 features + LogReg (see 09_baselines.png) |
| 10 | Train VGG16, InceptionV3, MobileNetV2, ResNet50 | done | val @0.5: ResNet50 F1 0.975 AUC 0.992; VGG16 F1 0.971 AUC 0.992; InceptionV3 F1 0.963 AUC 0.991; MobileNetV2 F1 0.955 AUC 0.988; Custom CNN F1 0.885 AUC 0.961 |
| 11 | Tuning + decision threshold on validation | done | cutoff rule: best F1 with recall >= 95% (else best F1); locked in models/cutoffs.json: VGG16 0.44, ResNet50 0.47, InceptionV3 0.54, MobileNetV2 0.39, Custom CNN 0.77 |
| 12 | Validation evaluation (CM, ROC, PR) | done | VGG16 F1 97.9% at 0.44 (recall 97.7%, spec 98.1%); ResNet50 97.5%; Mild weakest grade |
| C | GATE C | approved-gate | 2026-11-29: final model VGG16 (cutoff 0.44); score all 5 locked models once on test |
| 13 | Error analysis (recall per original grade, Grad-CAM) | done | VGG16 val: 11 errors (5 false alarms, 6 missed: 3 mild, 3 moderate); false alarms on blurry photos; flat Grad-CAM on saturated outputs |
| 14 | Final test (once) | done | 5 locked models, one touch each (override recorded): VGG16 F1 95.7% [94.0-97.3], ResNet50 97.1%, InceptionV3 96.1%, MobileNetV2 95.6%, Custom CNN 89.3%; McNemar custom vs each pretrained P < 1e-5; ResNet50 vs VGG16 P = 0.12 |
| 15 | Deployment | skip unless asked | |
| 16 | Monitoring plan | done | see Monitoring + retraining plan below |
| D | GATE D wrap-up | approved-gate | 2026-11-29: final report and 7-minute slides built from notebook figures |


Model rationale:
- traits: binary, 3,521 images (small), minority 49.1% (balanced), no datetime, no patient groups available
- baseline: majority-class dummy + always-DR dummy + frozen MobileNetV2 features with logistic regression (class_weight=balanced)
- candidates: ImageNet-pretrained VGG16, InceptionV3, MobileNetV2, ResNet50; two-stage fine-tuning, augmentation layers in model, class weights, early stopping on val loss
- ruled out: 5-grade classifier (Severe 180 images); training from scratch as main model (small data) - custom CNN kept only as the control for research question 2
- metric: F1 on DR class (validation) primary; recall, specificity, AUC-ROC, PR-AUC secondary

## Gate approvals
- Gate A: approved 2026-11-29 (remove 137 duplicate copies, remove 4 conflicting-label photos -> 3,521 images; problem contract approved)
- Gate B: approved 2026-11-29 (baselines + custom CNN + 4 pretrained CNNs, CPU training)
- Override: red flag neural-net-small-data - user approved CNN training on 3,521 images 2026-11-29 - reason: image task; pretrained fine-tuning is the standard small-data approach; custom CNN is the research control
- Gate C: approved 2026-11-29 (final model VGG16, cutoff 0.44, chosen on validation before any test use)
- Override: final test - user approved scoring all 5 locked models once each on the test set 2026-11-29 - reason: report table needs every model; model choice and cutoffs fixed before testing, no tuning after

## Design notes
- Keras pretrained nets expect their own preprocess_input; each model gets its own scaling, custom CNN gets /255.
- Positive class = DR, set explicitly in one shared metric function.
- Report AUC-ROC and PR-AUC beside precision, recall, specificity and F1.
- Binary task is near-balanced (DR 1,857 vs No DR 1,805); imbalance matters inside DR (Mild 370, Severe 193) - report recall per original grade.
- Check duplicates (perceptual hash) before the split to avoid leakage.

## Step 3 problem contract (proposed)
- Unit: one fundus photo. Target: label 1 = DR (grade 1-4), 0 = No DR. Positive class = DR.
- Input at prediction time: image pixels only (no grade, filename, folder).
- Cleaning proposal: keep 1 copy per exact-phash group (-137), drop 4 conflicting-label groups (-4) -> 3,521 images (No DR 1,792 / DR 1,729).
- Split: 70/15/15 stratified by 5-grade label, after cleaning; test touched once (guard.final_test).
- Selection metric: F1 on DR class (validation). Also: recall, precision, specificity, accuracy, AUC-ROC, PR-AUC, confusion matrix, DR recall per grade.
- Threshold: chosen on validation only; screening favors recall.
- Baselines: majority class (No DR) 50.9% acc; always-DR F1 0.66; frozen pretrained features + logistic regression.
- Constraints: CPU only (Py 3.13, TF 2.21); no patient IDs -> both eyes of a patient may cross splits (limitation).
- Figure 04_cleaning_before_after.png: Cleaning removed 141 images (137 duplicate copies + 4 conflicting-label photos). Most removed images were DR, so No DR is now slightly the majority (1,792 vs 1,729).
- Figure 06_split_grade_mix.png: Train, validation and test have the same mix of grades, so scores on validation and test are fair previews of how the model handles every grade, including the rare ones.
- Figure 02_distributions.png: Histograms of 2 numeric features; 0 are strongly skewed (none), which matters for scaling and outliers.

## Environment notes
- 2026-11-29: Cell 9 froze 6 h on the Mac (first real TensorFlow op). Likely cause: pandas/pyarrow imported before TensorFlow. Fix: import tensorflow first; simpler tf.data (no parallel map, no augmentation inside tf.data).
- Figure 07_augmentation_examples.png: Each row is one training image and 5 random versions (flip, rotation up to 36 degrees, zoom up to 10%). The lesions stay visible, so the model sees more variety without wrong labels.
- Figure 09_baselines.png: Guessing gives F1 = 0 (always No DR) or 0.66 (always DR). Frozen features + logistic regression reach F1 = 0.95. Every CNN must beat this line.
- Figure 10_speed_test.png: Worst-case training time on this Mac is 107 minutes in total; the slowest model is VGG16. Early stopping usually ends training sooner.
- Figure 10_custom_cnn_training.png: Custom CNN: best epoch 10 of 15, validation AUC 95.5%, validation loss 0.324. Train and validation lines close together means little overfitting.
- Figure 10_mobilenetv2_training.png: MobileNetV2: best epoch 15 of 15, validation AUC 98.8%, validation loss 0.134. Train and validation lines close together means little overfitting.
- Figure 10_resnet50_training.png: ResNet50: best epoch 15 of 15, validation AUC 98.9%, validation loss 0.096. Train and validation lines close together means little overfitting.
- Figure 10_inceptionv3_training.png: InceptionV3: best epoch 15 of 15, validation AUC 99.1%, validation loss 0.113. Train and validation lines close together means little overfitting.
- Figure 10_vgg16_training.png: VGG16: best epoch 9 of 12, validation AUC 99.1%, validation loss 0.101. Train and validation lines close together means little overfitting.

## Validation notes (2026-11-29)
- Mild is the weakest grade for every model (DR recall 0.86-0.92 at cutoff 0.5); Severe and Proliferative 0.96-1.00 for pretrained models.
- InceptionV3, MobileNetV2, ResNet50 had their best epoch at the last epoch (15), so longer fine-tuning might help a little.
- Leakage check: 0 validation images have an exact-hash twin in train; 96 have a look-alike (phash distance <= 4). Accuracy on those 96 is not higher than on the other 433 (ResNet50 0.969 vs 0.977), so look-alikes do not explain the high scores.
- No hyperparameter search was run (fixed config from Gate B); only the decision cutoff is tuned on validation.
- Figure 12_model_comparison.png: ResNet50 has the best validation F1 (97.5%). All pretrained models beat the custom CNN (88.5%) and every baseline.
- Figure 12_confusion_matrices.png: Missed DR cases (false negatives) out of 260: Custom CNN 26, MobileNetV2 15, ResNet50 6, InceptionV3 10, VGG16 10. Fewer missed DR cases means safer screening.
- Figure 12_roc_pr_curves.png: All pretrained models hug the top-left (ROC) and top-right (PR) corners with AUC near 99%, far above random guessing; the custom CNN curve sits clearly lower.
- Figure 12_recall_per_grade.png: Mild DR is the hardest stage for every model (lowest recall); Severe and Proliferative DR are caught almost always by the pretrained models.
- Figure 11_cutoff_choice.png: VGG16: cutoff 0.44 keeps recall at 97.7% with F1 97.9%. Cutoffs for all models were fixed on validation and saved before testing.
- Figure 13_confidence_histogram.png: Most images sit near 0 or 1, so VGG16 is confident; the 11 mistakes (2.1%) are the few images near or on the wrong side of the cutoff.
- Figure 13_gradcam_examples.png: Grad-CAM heatmaps: red areas drove the DR prediction. For correctly caught DR the heat should sit on lesions inside the retina, not on the border or background.
- Step 14 final test: f1_score=0.9570 (touch 1, 2026-11-29)
- Step 14 final test: f1_score=0.8930 (touch 2, 2026-11-29)
- Step 14 final test: f1_score=0.9555 (touch 3, 2026-11-29)
- Step 14 final test: f1_score=0.9710 (touch 4, 2026-11-29)
- Step 14 final test: f1_score=0.9611 (touch 5, 2026-11-29)
- Figure 14_test_confusion_matrices.png: Test set: missed DR cases out of 260: Custom CNN 43, MobileNetV2 13, ResNet50 9, InceptionV3 13, VGG16 15.
- Figure 14_val_vs_test_f1.png: Validation and test F1 differ by at most 2.2% for any model, so the validation results were a fair preview and the models were not over-tuned to validation.
- Figure 14_test_recall_per_grade.png: On the test set VGG16 catches the least DR in Mild (n=51) (88.2%); mild disease remains the hardest case.
- Figure 14_test_f1_confidence.png: Error bars show the 95% range of test F1. Overlapping bars (pretrained models) mean those models are statistically tied; the custom CNN bar sits clearly lower.

## Monitoring + retraining plan (step 16)
- Inputs to watch: share of blurry or dark photos (blur score, mean brightness), camera or clinic source, image size and filter version; a shift from the APTOS-like distribution triggers a review.
- Predictions to watch: weekly share of photos flagged DR and the mean predicted probability; a change of more than 10 percentage points from the validation share (49%) triggers a review.
- Performance check: graders re-read a random monthly sample of cleared photos; if recall on that sample drops below 90%, or specificity below 90%, retrain.
- Retraining reuses this pipeline from step 1: hash-based duplicate check, stratified split with a new locked test set, the same per-model preprocessing, cutoff chosen on validation, one final test.

## Wrap-up (Gate D)
- Gate D: approved 2026-11-29 (wrap-up report: final report and slides delivered; deployment not requested)
- Deliverables: final report (NAR journal format, 7 pages) and a 13-slide final presentation, both using figures from ml_pipeline/figures.
