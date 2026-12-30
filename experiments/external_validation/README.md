# External validation on Messidor-2 and IDRiD

Scores the five saved models on photos from other hospitals. No retraining and no new cutoffs.

## Messidor-2

1. Request the images at https://www.adcis.net/en/third-party/messidor2/ (free, research and education only; redistribution is prohibited).
2. Download `messidor_data.csv` from https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades
3. Unzip everything into `data/messidor2/`, including the image pairing spreadsheet.
4. Run `python3.13 external_test.py messidor2`. Results go to `results_messidor2/`.

## IDRiD

1. Get `B. Disease Grading.zip` (516 photos, CC BY 4.0) from https://ieee-dataport.org/open-access/indian-diabetic-retinopathy-image-dataset-idrid (free account) or the re-upload at https://zenodo.org/records/17219542
2. Unzip it into `data/idrid/`.
3. Run `python3.13 external_test.py idrid`. Results go to `results_idrid/`.

Cite Porwal et al. 2018 (doi:10.3390/data3030025).

## Check

`python3.13 external_test.py --check` confirms that the saved models reproduce their stored APTOS validation predictions.

Publications that use Messidor-2 must cite Decencière et al. 2014 (doi:10.5566/ias.1155), Abràmoff et al. 2013 (doi:10.1001/jamaophthalmol.2013.1743) and Krause et al. 2018 (doi:10.1016/j.ophtha.2018.01.034), and include: "Kindly provided by the Messidor program partners (see https://www.adcis.net/en/third-party/messidor/)."
