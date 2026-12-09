# Loan Default Dataset: Data Dictionary

This dictionary describes the synthetic loan-default data used by the
training workflow referenced in the [training and evaluation guide](https://github.com/facquah20/loan-risk/blob/main/ml/docs/model-training-and-evaluation.md).
The field names and cleaning behavior follow the source project's
[`data_processing.py`](https://github.com/facquah20/loan-risk/blob/main/ml/src/housing/data_processing.py).

The source is synthetic. A field description explains how a column is used; it
does not establish that the generated values describe real borrowers or that
the feature has a causal relationship with default.

## What goes into training

The raw CSV has 23 input columns and the `loan_default` outcome. Cleaning
removes the record identifier, replaces `application_date` with
`application_year` and `application_month`, and leaves 23 predictors. The
outcome is kept separately as `y`; it must never be included in the predictor
matrix `X`.

| Source field | Meaning | Role after cleaning |
| --- | --- | --- |
| `loan_id` | Record or loan-application identifier. Used to check duplicate and conflicting records, not as a predictor. | Dropped |
| `application_date` | Date the application was recorded. Parsed with day-first handling; invalid or missing dates produce missing derived values. | Replaced by `application_year` and `application_month` |
| `age` | Borrower's recorded age, in years. | Numeric predictor |
| `gender` | Borrower's recorded gender category. | Categorical predictor |
| `marital_status` | Borrower's recorded marital-status category. | Categorical predictor |
| `dependents` | Number of dependents recorded for the borrower. | Numeric predictor |
| `education` | Recorded education category. The dataset does not define whether this means highest completed or another education measure. | Categorical predictor |
| `employment_status` | Recorded employment-status category. | Categorical predictor |
| `years_employed` | Recorded employment duration, in years. The dataset does not specify whether this is time in the current job or total work experience. | Numeric predictor |
| `region` | Borrower's recorded region. Observed values use Ghanaian region names. | Categorical predictor |
| `monthly_income_ghs` | Recorded monthly income, in Ghana cedis (GHS). | Numeric predictor |
| `loan_purpose` | Recorded purpose of the loan application. | Categorical predictor |
| `loan_amount_ghs` | Requested loan amount, in Ghana cedis (GHS). | Numeric predictor |
| `loan_term_months` | Requested loan duration, in months. | Numeric predictor |
| `interest_rate_pct` | Recorded interest rate for the requested loan, as a percentage. The source does not specify whether this is nominal, effective, annual, or another rate convention. | Numeric predictor |
| `credit_score` | Recorded credit-score value. The source does not identify a bureau or scoring system. Cleaning accepts values from 300 through 850. | Numeric predictor |
| `previous_loans` | Number of previous loans recorded for the borrower. The source does not define inclusion criteria, such as whether closed loans are counted. | Numeric predictor |
| `late_payments_12m` | Number of late payments recorded for the preceding 12 months. The source does not define how late a payment must be to count. | Numeric predictor |
| `existing_debt_ghs` | Recorded existing debt amount, in Ghana cedis (GHS). The source does not specify whether this is an outstanding balance or another debt measure. | Numeric predictor |
| `has_collateral` | Whether collateral is recorded for the application. | Categorical predictor (`yes`/`no`) |
| `owns_home` | Whether home ownership is recorded for the borrower. The source does not define ownership or occupancy criteria. | Categorical predictor (`yes`/`no`) |
| `savings_balance_ghs` | Recorded savings balance, in Ghana cedis (GHS). | Numeric predictor |
| `application_channel` | Recorded channel through which the application was submitted. | Categorical predictor |
| `application_year` | Calendar year derived from `application_date`. | Numeric predictor |
| `application_month` | Calendar month (1–12) derived from `application_date`. | Numeric predictor |
| `loan_default` | Binary outcome label: `1` means default and `0` means no default. The source does not define the event criteria or follow-up horizon used to assign this label. | Target `y`; not a predictor |

## Categories observed in the training data

These are values observed by the fitted preprocessing pipeline, not a
guarantee that future data can contain only these values:

| Field | Observed categories |
| --- | --- |
| `gender` | `female`, `male` |
| `marital_status` | `divorced`, `married`, `single`, `widowed` |
| `education` | `bachelor`, `diploma`, `high school`, `master`, `phd` |
| `employment_status` | `retired`, `salaried`, `self-employed`, `student`, `unemployed` |
| `region` | `ashanti`, `central`, `eastern`, `greater accra`, `northern`, `volta`, `western` |
| `loan_purpose` | `agriculture`, `business`, `education`, `home improvement`, `medical`, `personal`, `vehicle` |
| `has_collateral` | `no`, `yes` |
| `owns_home` | `no`, `yes` |
| `application_channel` | `agent`, `branch`, `mobile app`, `online` |

Text categories are trimmed and lowercased. Known spellings are normalized:
`m`/`f` to `male`/`female`; `bachelors`/`masters` to `bachelor`/`master`;
`highschool` to `high school`; `self employed` to `self-employed`;
`western region` to `western`; `y`/`n` to `yes`/`no`; and `mobile` to
`mobile app`. Other category values are retained. The fitted one-hot encoder
ignores categories it did not see during training.

## Cleaning and missing values

The documented source cleaning rules treat implausible numeric values as
missing:

- `age`: outside 18–100 years.
- `dependents`, `previous_loans`, `late_payments_12m`: negative values.
- `years_employed`: negative, over 70, or greater than `age - 14`.
- `monthly_income_ghs`, `existing_debt_ghs`, `savings_balance_ghs`: negative.
- `loan_amount_ghs`, `loan_term_months`: zero or negative.
- `interest_rate_pct`: outside 0–100.
- `credit_score`: outside 300–850.

Numeric strings have non-numeric characters stripped before conversion;
unparseable values become missing. Missing numeric predictors are imputed with
the training-set median. Missing categorical predictors are imputed with the
training-set most frequent category. Numeric predictors are standardized, and
categorical predictors are one-hot encoded. These learned preprocessing steps
must be fitted on the training partition only and then reused unchanged for
validation, test, and inference data.

## Modeling cautions

- Split features and target before fitting preprocessing to avoid leakage.
- Do not use `loan_id` as a model feature or `loan_default` as an input at
  prediction time.
- If predicting later applications, use a chronological split based on
  `application_year` and `application_month`; a random split does not measure
  future-period performance.
- The source does not document several operational definitions (including the
  default horizon, credit-score source, and some monetary/tenure measurement
  details). Verify these definitions before treating the model as decision
  support.
- Model training and evaluation use synthetic records. Their observed patterns
  and reported metrics should not be generalized to real borrowers.
