# First EMI · Vehicle Loan Risk Lab

**How many missed first payments can a review team identify with a limited queue?** This project compares four classifiers on 233,154 L&T vehicle loans and lets you test the trade-off using an interactive dashboard.

[Offline explorer](docs/index.html) · [Example case PDF](reports/example.pdf) · [Model card](MODEL_CARD.md) · [Data guide](data/README.md) · [Run and publish](DEPLOY.md)

Download the repository and double-click **docs/index.html** to filter by month, switch models and adjust the review cutoff. It works offline. GitHub's source viewer shows HTML code. The [deployment guide](DEPLOY.md) explains how to share a live link.

![Portfolio miss rate, ROC curves, calibration and review workload](reports/overview.png)

## What the analysis found

- **21.71%** of labelled loans missed the first instalment on its due date. The observed rate increased from 13.9% in the lowest reported LTV band to 25.9% in the 80–89% band. It fell to 22.6% for the much smaller 90%+ group (1,219 loans).
- **Calibration drift mattered.** LightGBM estimated a mean of 18.94% after sigmoid calibration. October's observed rate was 23.51%. The raw model's mean was closer at 21.54%. Recalibrating on September worsened October Brier scores across all four classifiers.
- **Queue size changed sharply.** Moving the LightGBM threshold from 25% to 20% captured 7,380 more misses and added 26,603 reviews. The simulator lets you assign fictional error costs to see how assumptions affect this comparison.

## Run in Windows PowerShell

Use 64-bit Python 3.12. Open PowerShell inside the extracted directory containing app.py.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The runtime uses the four saved models and aggregate results. No Kaggle login, retraining, API key or GPU is required. Stop with Ctrl+C.

## Run on Linux or macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For missing OpenMP libraries use libgomp1 on Debian/Ubuntu or libomp on macOS.

## A 90-second demo

1. **Portfolio** — filter October, compare bureau groups and hover over the LTV heatmap for counts.
2. **Loan simulator** — switch between Established and Recent arrears. The default LightGBM predictions move from 7.25% to 39.14%. Inspect SHAP effects and export the case to PDF or JSON.
3. **Review simulator** — change the threshold from 25% to 20%. Compare missed cases, unnecessary flags and the assumed cost. The threshold changes routing only.
4. **Model evidence** — toggle ROC and precision-recall curves, compare raw and calibrated Brier scores, then inspect the global drivers.
5. **Group audit** — compare recall and false positive rates by age, employment and bureau coverage. Check the denominators before interpreting gaps.

## Evaluation

All four models use a common feature set. The training script tunes XGBoost over eight seeded Optuna trials on early September and selects the model with the lowest raw validation Brier score. LightGBM won that comparison. October remained separate from model selection and calibration.

| Stage | Disbursal window in 2018 | Loans | Misses |
|---|---|---:|---:|
| Fit | August | 68,002 | 14,666 |
| Selection | September 1–12 | 16,177 | 3,203 |
| Calibration | September 13–30 | 50,611 | 9,612 |
| Out-of-time test | October | 98,364 | 23,130 |

After selection, each base model was refitted on the first 84,179 loans. The app serves sigmoid-calibrated probabilities so contributions remain additive in log odds. Isotonic calibration is included as an evaluation benchmark.

| October model | ROC AUC | Average precision | Raw Brier ↓ | Sigmoid Brier ↓ | Isotonic Brier ↓ |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.6101 | 0.3123 | 0.17537 | 0.17708 | 0.17713 |
| XGBoost | 0.6194 | 0.3198 | 0.17461 | 0.17630 | 0.17636 |
| LightGBM | 0.6198 | 0.3203 | 0.17438 | 0.17613 | 0.17618 |
| CatBoost | 0.6201 | 0.3229 | 0.17426 | 0.17599 | 0.17602 |

ROC AUC and average precision refer to sigmoid outputs. The no-skill average precision reference is 0.2351. CatBoost edged ahead on this holdout. Differences between tree models were small. Ranking strength is modest, and probability estimates show material drift. [Full metrics](reports/metrics.csv)

## Repository map

| File | Role |
|---|---|
| [app.py](app.py) | Five Streamlit views and Plotly interactions |
| [risk.py](risk.py) | Input validation, 19 features, native inference and local SHAP effects |
| [train.py](train.py) | Chronological split, tuning, calibration, model export and evaluation |
| [portfolio.sql](portfolio.sql) | DuckDB cohort aggregation |
| [api.py](api.py) | Optional FastAPI scoring endpoint |
| [case_report.py](case_report.py) | In-memory PDF generation |
| [publish_reports.py](publish_reports.py) | Recreate offline HTML, summary figure and PDF |
| [models/](models/) | Four portable model files and calibration metadata |
| [reports/](reports/) | Aggregate tables, validation curves, model diagnostics and fictional examples |
| [tests/](tests/) | Automated tests for feature handling, model parity, API and dashboard |

## Reproduce and verify

Install the development environment. The commands below assume an activated environment. On Windows replace `python` with `.\.venv\Scripts\python.exe` if needed.

```bash
python -m pip install -r development.txt
python -m pytest -q
python publish_reports.py
```

To retrain, obtain the [source training CSV](data/README.md) and use a working copy. Training replaces models and evaluation files.

```bash
python train.py --csv data/train.csv
python publish_reports.py
python -m pytest -q
```

## Scope

An independent educational analysis of the [L&T Vehicle Loan Default Prediction competition dataset](https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction). The label describes the first EMI on its due date. It says nothing about later recovery or lifetime loss. Use fictional examples only. The score is illustrative and unrelated to CIBIL. The project does not make lending decisions. See the [model card](MODEL_CARD.md) for feature availability, temporal assumptions and limitations.
