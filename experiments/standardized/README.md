# Retraining without the outline shortcut

In the filtered APTOS copy, the outline of the photo alone predicts DR (see `../external_validation/outline_check.py`).
Here every photo gets the same outline and scale before the same filter, and the five networks are retrained
with the paper's splits, recipe and seed.

1. Put the original APTOS 2019 training photos in `data/aptos_raw/` (subfolders are fine).
   Source: https://www.kaggle.com/competitions/aptos2019-blindness-detection/data (`train_images`)
2. `python3.13 check_raw.py` confirms they are the originals of the paper's copy.
3. `python3.13 standardize.py aptos` (add `--data <folder>` here and in step 2 if the photos are elsewhere) and `python3.13 standardize.py idrid`
4. `python3.13 train.py`
5. `python3.13 retest.py aptos`, then `retest.py idrid`
6. `python3.13 compare.py` compares the paper and retrained models; `camera_check.py` tests photo size alone
7. Last, once: `standardize.py messidor2`, `retest.py messidor2`, then `compare_messidor2.py` (done; Messidor-2 is no longer an untouched test)

Report openly: this is the second use of the APTOS test photos, and IDRiD influenced the redesign.
Messidor-2 was the only untouched test, scored once.
