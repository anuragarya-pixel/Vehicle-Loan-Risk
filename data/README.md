# Data provenance and preparation

Source: [L&T Vehicle Loan Default Prediction](https://www.kaggle.com/datasets/mamtadhaker/lt-vehicle-loan-default-prediction), Kaggle mirror by Mamta Dhaker of the L&T Financial Services and Analytics Vidhya FinHack challenge. All credit for the source records remains with the original providers. This project is independent of L&T.

1. Open the link, review its usage terms and download the archive. Sign in if prompted.
2. Extract it locally. Keep the original data_dictionary.csv for reference.
3. Put the unedited train.csv in this directory, or pass its absolute path to train.py using --csv. Never resave it in Excel. The training script verifies the file byte for byte using SHA-256.
4. Run the reproduction commands in the main README. The unlabelled competition test.csv is unused. The October holdout comes from train.csv.
5. Keep source files private. Review source terms before publishing derived artifacts. Source redistribution permission has not been established. Git ignores the raw data directory except for this guide.

Expected SHA-256 for train.csv

```text
f515a34e7f72446b520b128f4ccfab7cf7761860b44e789765eb640a4e6383d6
```

The file has 41 columns and 233,154 distinct row IDs. The binary field loan_default has 50,611 positives. The dictionary defines a positive as a first-EMI payment default on the due date. The only blank field found was Employment.Type (7,661 rows). Unknown employment is retained explicitly in reports. Empty cells and numeric bureau placeholder codes have different meanings.

| Scenario field | Source | Interpretation |
|---|---|---|
| amount, cost, ltv | disbursed_amount, asset_cost, ltv | Amounts in INR for display, reported loan-to-value in percentage points |
| bureau | PERFORM_CNS.SCORE | 0 for no history, 11 or 14–18 for other unscored reasons, 300–890 for scored records |
| accounts, active, overdue | PRI.NO.OF.ACCTS, PRI.ACTIVE.ACCTS, PRI.OVERDUE.ACCTS | Primary credit account counts |
| balance, emi | PRI.CURRENT.BALANCE, PRIMARY.INSTAL.AMT | Primary outstanding balance and existing instalment amount |
| recent, late | NEW.ACCTS.IN.LAST.SIX.MONTHS, DELINQUENT.ACCTS.IN.LAST.SIX.MONTHS | Recent new and delinquent accounts |
| inquiries | NO.OF_INQUIRIES | Bureau enquiry count |
| months | CREDIT.HISTORY.LENGTH | Parsed as 12 × years + months |

The field mapping lives in risk.py. Employment, date of birth and disbursal date support reporting or validation only. No direct IDs, proof-of-identity flags, supplier codes or locations enter the models. Regular income is absent, so DTI and loan-to-income are unavailable. The UI shows the recorded LTV separately from the ratio of disbursed amount to vehicle cost.
