# Refactoring report

The project's code was merged into one notebook, `notebook.ipynb`, on 2 January 2027. No scientific method was changed.

## Before and after

| | Before | After |
|---|---|---|
| Notebooks | 1 (`diabetic.ipynb`) | 1 (`notebook.ipynb`) |
| Python files | 19 | 0 |
| Lines of code | about 2,900 | about 1,000 |
| Order of execution | notebook, then scripts by hand in several folders | run all cells from top to bottom |

## Removed redundant code

- `ml_pipeline/guard.py` (529 lines). The notebook used only its split, figure and log functions. The split is now a few lines in Cell 8. The one-time test lock is gone; the saved predictions and the check in the last cell replace it.
- The speed test, and the generic charts (missing values, target balance, correlations) that said nothing about photographs.
- Separate training cells for each network, and figures that repeated a table.
- `report_figures/make_report_figures.py`, which redrew the notebook's figures. The notebook now draws them at print quality. `figures/` still holds the files used in the paper.

## Consolidated implementations

| Task | Versions before | Now |
|---|---|---|
| Training one network | 3 | `trainModel` (Cell 9) |
| Scores | 2 | `getScores` (Cell 12) |
| Cutoff rule | 2 | `chooseCutoff` (Cell 12) |
| McNemar test | 3 | `mcNemar` (Cell 12) |
| Bootstrap by patient | 2 | `resamplePatients` (Cell 12) |
| Scoring an external dataset | 2 | `evaluateDataset` (Cell 12) |

## Optimizations

- APTOS photographs are read once and kept in memory. Every later step uses that array.
- Each original photograph is read once to make all its versions, which are kept in `output/prepared/`.
- All datasets are opened from exact paths. Searching through folders and matching file names by pattern were removed.
- The trained networks are loaded once.

## Methodological changes

- **Results in the paper:** none changed.
- **Random seed:** each network now gets the seed just before its training. In the original main study the seed was set once, so retraining the main study gives slightly different weights than the saved ones.
- **Added:** the look-alike check is also shown at the locked cutoff (97.9% against 97.5%), next to the original result at cutoff 0.5 (96.9% against 97.7%). The direction depends on the cutoff, so the check shows no clear advantage for look-alikes.
- **No hyperparameter search** was ever run, and none was added. Only the decision cutoff is chosen on validation photographs.
- **Leakage:** cleaning comes before the split, and the notebook stops if a copy crosses it or if the split differs from the saved one. Cutoffs use validation photographs only.

## Files

- **Removed:** `diabetic.ipynb`, `ml_pipeline/`, `report_figures/`, `experiments/`. They remain in the Git history (commit `a3c33c7`).
- **Moved unchanged:** `splits/`, predictions, scores and histories to `results/`; `PIPELINE.md` to `results/experiment_log.md`; the figures of the paper to `figures/`.
- **Kept in place:** all datasets in `data/`. They were not renamed, moved or copied.

## Verification

Tested on 2 January 2027 on a MacBook with Apple silicon, CPU only, Python 3.13.12 and TensorFlow 2.21.0.

| Test | Result |
|---|---|
| Whole notebook, fresh kernel, first to last cell, default settings | 41 of 41 code cells ran without errors |
| Comparison with the verified results (Cell 41) | 20 of 20 checks the same: cutoffs, all predictions, all score tables, duplicate experiment and network weights |
| Training code, tiny version (`quickTest` with all four switches) | ran without errors |
| One network trained at full length (MobileNetV2, standardized photographs) | 9 epochs and cutoff 0.17, as saved; validation AUC 97.63% against 97.65% |

Scores are compared to 0.00001. The published notebook is the file from the first test, with its outputs. In that run the original photographs had already been prepared; an earlier full run prepared them from the originals and passed its 19 checks.

## Not verified

- Only one network was trained again at full length. Retraining all ten takes about 4 hours, and the 20 trainings of the duplicate experiment take longer.
- Google Colab was not tested.
