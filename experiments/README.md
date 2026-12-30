# Follow-up experiments

The main notebook reports high scores on a held-out part of APTOS 2019. These experiments test whether those scores can be trusted.

| Folder | Question | Main result |
|---|---|---|
| `duplicate_test/` | Do duplicate photos across the train-test split raise the scores? | No measurable effect on fine-tuned MobileNetV2 (binary: -0.14 points, 95% CI -0.44 to 0.16) |
| `external_validation/` | Do the saved models work on IDRiD and Messidor-2, and do they use shortcuts? | No. On IDRiD they flag at least 97% of healthy eyes; on Messidor-2 no AUC-ROC exceeds 50%. The retina's outline alone predicts the APTOS labels with 90-92% accuracy |
| `standardized/` | Does giving every photo the same outline and scale before training help? | Partly. AUC-ROC of the four pretrained models: 89.7-91.9% on IDRiD (which influenced the redesign), but 63.7-71.7% on Messidor-2 |

None of these models is suitable for clinical use.

Photos and model weights are not included. Get the datasets from their owners (links in the README of each folder).
Messidor-2 photos may not be redistributed. They were kindly provided by the Messidor program partners
(see https://www.adcis.net/en/third-party/messidor/).
