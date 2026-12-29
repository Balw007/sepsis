# Early sepsis warning from ICU records

Predicts the `SepsisLabel` of each ICU hour in the PhysioNet/Computing in Cardiology
Challenge 2019 data: 1,552,210 hourly rows, 40,336 patients, 1.8% of rows positive.
A study project, not a medical device.

Grew out of SepGuard, a B.Tech major project by Sahil Jain, Vivek Fulore and Balwinder Singh
Labana, guided by Dr. Dipti Jadhav. This version reworks the evaluation, so its results differ
from the thesis.

## Method
- Split by **patient** (70% train, 15% validation, 15% test).
- Row counters and `Patient_ID` are not features.
- Vitals and labs are carried forward from the same patient's earlier hours only, with a
  "measured yet" flag for each. Remaining gaps use medians from training patients.
- SMOTE is applied to training rows only.
- Model and thresholds are chosen on validation. The test set is used for reporting.

## Test results (6,051 unseen patients)
| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic regression | 0.794 | 0.082 |
| Random forest, class weights | 0.827 | 0.115 |
| **Random forest, SMOTE (chosen on validation)** | **0.832** | **0.117** |
| Gradient boosting | 0.839 | 0.116 |

A model with no skill would score a PR-AUC of 0.018.

| Chosen model | High-risk threshold | Medium-risk threshold |
|---|---|---|
| Sepsis hours caught | 29% | 75% |
| Alerted hours that are sepsis | 15% | 5% |
| Sepsis patients flagged at least once | 36% | 88% |
| Other patients flagged at least once | 1% | 44% |

## Limits
- Precision is low: most alerted hours are not sepsis.
- "Flagged at least once" does not measure how early the warning came.
- Without time in ICU (`ICULOS`), ROC-AUC falls to 0.804 and PR-AUC to 0.080 (gradient
  boosting), so the model leans noticeably on length of stay.
- One split, one dataset, no external validation, no official challenge utility score.

## Run
Put the Kaggle `archive.zip` in this folder, then:

    pip install -r requirements.txt
    python -m pytest
    python train.py

`train.py` writes `results.json` and `pr_curve.png`.
