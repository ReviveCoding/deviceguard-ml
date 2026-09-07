# IEEE-CIS Data Card

Evidence class: `V4_IEEE_CIS_PUBLIC_EXTERNAL`. This is the public Kaggle IEEE-CIS Fraud Detection benchmark, not Apple, Wallet, production, or prospective deployment data.

- Qualified transactions: 590,540; identities: 144,233.
- Fraud prevalence: 3.4990%.
- Identity join coverage: 24.4239%.
- TransactionID uniqueness passed in both source tables; core duplicate counts are zero.
- TransactionDT range: 86,400-15,811,131.
- `isFraud` domain is exactly {0, 1}.
- Source hashes, sizes, schemas, schema fingerprints, and access boundary are in `artifacts/v4/IEEE_CIS_SOURCE_MANIFEST.json`.
- Full column missingness and cardinality are in `artifacts/v4/IEEE_CIS_DATA_QA.json`.
- Raw CSV/ZIP files remain outside Git. Kaggle public test data were not used as labeled evidence.

## Temporal roles

| Role | Rows | TransactionDT min | TransactionDT max | Fraud prevalence |
|---|---:|---:|---:|---:|
| FIT | 295,270 | 86,400 | 7,306,520 | 3.3508% |
| VALIDATION | 70,864 | 7,306,535 | 9,083,719 | 3.4870% |
| CALIBRATION | 59,054 | 9,083,736 | 10,766,686 | 4.3689% |
| POLICY | 59,054 | 10,766,698 | 12,600,880 | 3.5408% |
| CANDIDATE_SELECTION | 53,149 | 12,600,919 | 14,159,456 | 3.0951% |
| LOCKED_FUTURE | 53,149 | 14,159,459 | 15,811,131 | 3.7291% |


## Feature contracts

`IEEE_FULL` contains permitted benchmark predictors after identifier, label, and time exclusion. `IEEE_EDGE` contains 14 publicly named transaction attributes with plausible transaction-time semantics. `IEEE_MIN` contains TransactionAmt, ProductCD, card4, and card6. Anonymous C/D/M/V fields and identity fields are FULL-only; no anonymous variable is described as a physical device signal. All encoding and imputation parameters were learned from FIT only.

Feature masking provides no formal privacy guarantee. No IEEE-CIS differential-privacy claim is made.
