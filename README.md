# Transaction Fraud Detection

Statistical inference and machine learning pipeline for card transaction fraud, with a tunable risk appetite, packaged as a serverless API.

## Overview

This project asks whether a transaction's amount, merchant category, time and cardholder profile can rank fraud well enough to prioritize reviews, and how a business can steer the trade-off between missed fraud and blocked good customers. It follows a complete workflow:

1. **Exploratory Data Analysis**: clean, visualize and engineer features from raw transactions, and fix a chronological train/validation split.
2. **Statistical Inference**: show with card-clustered bootstrap tests that the signals used by the model are real, not a guess.
3. **Predictive Modeling**: compare a lookup baseline, logistic regression, a linear SVM and a random forest, then freeze the best model and its threshold.
4. **Risk Appetite**: turn the model score into a decision controlled by one number between 0 and 1, plus named profiles, limits and a cost rule.
5. **Deployment**: serve the model and the risk policy as an AWS Lambda API (tested locally, not yet deployed).

## Dataset

Kartik Shenoy, [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection). The transactions are **synthetic**, generated with Sparkov. License: CC0 Public Domain.

| Window | Period | Transactions | Fraud |
|---|---|---|---|
| Train | 2019-01-01 to 2020-02-28 | 1,024,843 | 0.58% |
| Validation | 2020-03-01 to 2020-06-21 | 271,832 | 0.59% |
| Test (`fraudTest.csv`) | 2020-06-21 to 2020-12-31 | 555,719 | 0.39% |

All results describe Sparkov's simulated behavior. They do not show how the model would perform on real card fraud.

## Project Structure

```
├── data/processed/
│   └── sparkov_development.csv.gz       # Cleaned and engineered development data (train + validation)
├── datasets/kartik2112/fraud-detection/versions/1/
│   ├── fraudTrain.csv                   # Raw data from Kaggle
│   └── fraudTest.csv                    # Supplier's test file, used only for the final evaluation
├── models/
│   ├── fraud_model.joblib               # Frozen random forest, features and threshold
│   └── risk_policy.json                 # Calibration, operating table, profiles and the risk appetite dial
├── serverless/
│   ├── lambda_function.py               # AWS Lambda handler
│   ├── prepare-lambda.sh                # Layer build script
│   ├── requirements-layer.txt           # Layer dependencies (pinned)
│   └── demo/
│       ├── demo_transactions.json       # Five real test transactions that react differently to the dial
│       ├── demo_local.py                # Prints the decision matrix locally, no AWS needed
│       └── demo_api.sh                  # Calls the deployed API with the same transactions
├── 01_EDA_Preprocessing-2.ipynb         # Data exploration, cleaning and split
├── 02_Statistical_Inference-2.ipynb     # Original inference on amount and category
├── 02_Statistical_Inference-bis.ipynb   # Extended inference covering every feature of the model
├── 03_Machine_Learning.ipynb            # Model comparison, threshold and final evaluation
├── 04_Risk_Appetite.ipynb               # Risk appetite dial, profiles, cost rule and the policy file
└── README.md
```

## Key Results

### Statistical Inference

The extended inference notebook tests the design choices of the model on the validation window. Each test is a one-sided paired comparison with a card-clustered bootstrap (2,000 draws) and a Holm correction.

| Hypothesis | Change in AP (95% CI) | Supported |
|---|---|---|
| H1. The random forest beats the amount-and-category lookup | +27.0 pp [+24.1, +30.4] | Yes |
| H2. Adding `hour` helps | +10.4 pp [+8.8, +11.9] | Yes |
| H3a. Adding `day_of_week` helps | -0.6 pp [-1.4, +0.1] | No |
| H3b. Adding `age_years` helps | +4.8 pp [+3.7, +5.9] | Yes |
| H3c. Adding `distance_km` helps | +0.3 pp [-0.3, +0.9] | No |
| H4. The forest beats an unsupervised Gaussian mixture | +75.2 pp [+72.8, +77.2] | Yes |

`day_of_week` and `distance_km` add no measurable ranking value. The model still uses them, so they are harmless but not justified by the evidence.

### Model Performance

| Metric (validation) | Random forest | Lookup baseline | Logistic regression | Linear SVM | Dummy |
|---|---|---|---|---|---|
| Average precision | 0.876 | 0.600 | 0.442 | 0.426 | 0.006 |
| ROC-AUC | 0.992 | 0.986 | 0.910 | 0.904 | 0.500 |

The tuned random forest is the deployed model. On the test file it reaches average precision 0.824 and ROC-AUC 0.972. At the frozen threshold of 0.08 it catches 87.0% of frauds (1,866 of 2,145) with 41.5% precision, and flags 0.81% of transactions.

### Risk Appetite

The score is the share of the 100 trees that vote fraud. A threshold of 0.08 flags a transaction when at least 8 trees agree. Some frauds receive zero votes, so **no threshold catches all fraud**: 3.5% of validation frauds and 5.1% of test frauds are invisible at every setting.

`risk_appetite` is a float from 0 (most cautious) to 1 (most permissive). It moves the false positive rate by a constant factor per step and is anchored on three points: 0 is the most sensitive threshold, 0.5 is the model's frozen threshold, and 1 is a floor false positive rate of 0.005%. Results on the test file:

| `risk_appetite` | Threshold | Frauds caught | Good transactions flagged | Fraud missed (USD) |
|---|---|---|---|---|
| 0.0 | 0.01 | 94.9% | 4.60% | $6,203 |
| 0.2 | 0.03 | 90.5% | 1.28% | $16,023 |
| 0.5 | 0.08 | 87.0% | 0.47% | $29,635 |
| 0.7 | 0.30 | 78.7% | 0.07% | $95,322 |
| 0.9 | 0.71 | 60.2% | 0.01% | $336,327 |
| 1.0 | 0.82 | 51.1% | 0.007% | $445,374 |

Thresholds move in whole tree votes, so the dial is a step function that never reverses. Thresholds are chosen on the validation window and confirmed on the test file.

## API Usage

The Lambda scores one transaction per request.

**Request:**
```bash
curl -X POST https://sw2m7si3hlgzfvjx3ah5jhlyje0xxare.lambda-url.ca-central-1.on.aws/ \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {
      "amt": 701.81,
      "category": "misc_net",
      "trans_date_trans_time": "2020-06-22 00:06:40",
      "dob": "1994-05-31",
      "lat": 30.459, "long": -90.9027,
      "merch_lat": 30.652786, "merch_long": -90.206798
    },
    "risk_appetite": 0.3
  }'
```

**Response:**
```json
{
  "decision": "flag",
  "flag": true,
  "score": 0.3,
  "fraud_probability": 0.270833,
  "threshold": 0.04,
  "rule": "risk_appetite:0.300",
  "policy": "1.0+ea7f31d43adf",
  "request_id": "7c1d2e3a-0000-4000-8000-000000000002"
}
```

The same transaction at other settings: `risk_appetite` 0.0, 0.5 and 0.7 flag it, and 0.9 approves it.

**Demo.** `serverless/demo/` holds five real test transactions whose decisions change at different dial values. `python serverless/demo/demo_local.py` prints the matrix without AWS, and `serverless/demo/demo_api.sh <endpoint>` runs the same calls against a deployed API.

A direct invocation takes the same JSON as the event. Through an API Gateway or Function URL, the response is wrapped as `{"statusCode": ..., "headers": ..., "body": "<the JSON as a string>"}`. The transaction fields may also sit at the top level of the payload instead of under `"transaction"`.

### Timestamp convention

> **`trans_date_trans_time` must use the same clock as the training data.** The model's `hour` feature, the second strongest after the amount, was learned from the clock time written in the Sparkov data. We assume that this is the cardholder's local time and that callers send the same. The Lambda uses the time exactly as written and **ignores any UTC offset** (`+02:00`, `Z`). If your callers send UTC, convert the time to the cardholder's local time first, otherwise night-time fraud is misjudged. This assumption has not been confirmed for real callers and may need to be amended.

### Transaction fields

| Field | Description |
|---|---|
| `amt` | Transaction amount (a number, 0 or more) |
| `category` | Merchant category. Must be one of the 14 training categories, otherwise the request is rejected with a 400 |
| `trans_date_trans_time` | ISO 8601 date and time, for example `2020-06-22 00:06:40`. See the timestamp convention above |
| `dob` | Cardholder's date of birth, for example `1994-05-31` |
| `lat`, `long` | Cardholder's coordinates |
| `merch_lat`, `merch_long` | Merchant's coordinates |

The Lambda derives the model features `hour`, `day_of_week`, `age_years` and `distance_km` from these fields. It never logs the transaction content.

### Choosing the risk

Send at most one of these keys. With none, the `balanced` profile applies, which equals `risk_appetite` 0.5.

| Key | Value | Meaning |
|---|---|---|
| `risk_appetite` | float, 0 to 1 | 0 is the most cautious, 1 the most permissive |
| `risk_profile` | `strict`, `balanced`, `lenient` | Named profile |
| `threshold` | float, 0 to 1 | Fraction of tree votes needed to flag |
| `constraints` | object | Any of `min_recall`, `max_fpr`, `max_flag_rate`, `min_precision`. An impossible request returns a 422 with the reachable values |
| `cost` | object | Any of `cost_review`, `cost_friction`, `loss_multiplier`, `fixed_fraud_cost`. Flags when the expected fraud loss exceeds the review and friction costs. The default cost values are placeholders |
| `base_rate` | float, 0 to 1 (optional) | Expected fraud base rate. Corrects the probability for a change in prevalence |

| Profile | Objective on validation | Frauds caught (test) | Good transactions flagged (test) |
|---|---|---|---|
| `strict` | recall of at least 93% | 90.5% | 1.28% |
| `balanced` | the frozen threshold 0.08 | 87.0% | 0.47% |
| `lenient` | false positive rate of at most 0.1% | 79.7% | 0.09% |

### Errors

| Status | Code | Cause |
|---|---|---|
| 400 | `missing_field`, `invalid_field`, `unknown_category` | A transaction field is absent, malformed or unknown |
| 400 | `invalid_risk_appetite`, `invalid_risk_profile`, `conflicting_selectors` | A bad risk value, or more than one selector |
| 400 | `invalid_json`, `empty_body`, `invalid_request` | The body cannot be read as a JSON object |
| 413 | `body_too_large` | The body exceeds 100,000 bytes |
| 422 | `infeasible_request` | The constraints cannot be met by any threshold |
| 500 | `internal_error` | Unexpected failure. The response carries only a generic message |

## Deployment

### Prerequisites

- Bash with `zip`, `unzip`, `gzip` and `find` (Linux, macOS, WSL or Git Bash)
- Python 3 with `pip`. Docker is optional
- AWS CLI configured with permission to publish layers and create functions

### Build the Lambda layer

```bash
cd serverless
chmod +x prepare-lambda.sh
./prepare-lambda.sh                 # installs the Linux wheels with pip
USE_DOCKER=1 ./prepare-lambda.sh    # or inside the AWS Lambda Python 3.12 image
```

The script checks that `risk_policy.json` belongs to the model file and that the pinned scikit-learn matches the training version, then creates `fraud-detection-layer.zip` (about 72 MB zipped and 209 MB unpacked). The zip contains:

- `python/models/fraud_model.joblib.gz`: the model, gzip-compressed (62 MB to 13 MB), because the raw layer exceeds the 250 MB AWS limit
- `python/models/risk_policy.json`: the risk policy
- `python/`: numpy, scipy, scikit-learn, pandas and joblib

The zip is larger than 50 MB, so upload it to S3 and publish the layer from there.

### Deploy

1. Create a Lambda function: Python 3.12 runtime, **x86_64** architecture.
2. Paste `lambda_function.py` as the code, with the handler `lambda_function.lambda_handler`.
3. Attach the layer.
4. Set memory to **1024 MB or more** and timeout to 15 seconds or more. Memory use has not been measured on AWS. A cold start takes about 2.3 s locally, because the model is unpacked and verified.
5. Expose the function through a Function URL or API Gateway. Enable authentication. The API takes no card numbers, but it handles personal data (date of birth and location).

No environment variables are required. These are optional:

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_PATH` | `/opt/python/models/fraud_model.joblib` | Model location. The Lambda also accepts a `.gz` file next to it |
| `POLICY_PATH` | `/opt/python/models/risk_policy.json` | Risk policy location |
| `VERIFY_MODEL_HASH` | `true` | Refuse to start when the model does not match the policy |
| `ALLOW_VERSION_MISMATCH` | `false` | Allow a scikit-learn version different from the training version |
| `STRICT_CATEGORY` | `true` | Reject unknown merchant categories |
| `MAX_BODY_BYTES` | `100000` | Request body size limit |
| `LOG_LEVEL` | `INFO` | Logging level |

The risk policy lives inside the layer. Changing a profile or the dial floor means rebuilding and republishing the layer.

## Running Notebooks Locally

```bash
pip install pandas numpy matplotlib scipy "scikit-learn==1.7.1" joblib jinja2 jupyterlab
jupyter lab
```

Place `fraudTrain.csv` and `fraudTest.csv` in `datasets/kartik2112/fraud-detection/versions/1/`. Run the notebooks in order: 01, 02, 03, 04. Notebook 01 writes the development data, 03 writes `models/fraud_model.joblib`, and 04 writes `models/risk_policy.json`. Notebook 02 (the extended version `02_Statistical_Inference-bis.ipynb` replaces the original) refits the forests, so it takes about 15 minutes.

The model file is tied to scikit-learn 1.7.1. Use the same version to load it.

## Limitations

- The data are synthetic. Fraud in Sparkov follows generator rules, so high scores show that the model recovers those rules, not that it detects real fraud.
- The model scores each transaction alone. It has no card history features such as velocity or spend relative to the card's usual behavior.
- Fraud prevalence fell from 0.59% to 0.39% between validation and test. Thresholds are fixed per policy, so monitor the flag rate and recall, and rebuild the policy on recent labeled data when they drift.
- The cost rule uses placeholder cost figures. Replace them with business figures before use.
- Intervals describe variation across cards in one training run and one seed.

## Tech Stack

- Analysis: pandas, numpy, matplotlib, scipy
- Modeling: scikit-learn (RandomForestClassifier, LogisticRegression, LinearSVC, GaussianMixture, IsotonicRegression)
- Deployment: AWS Lambda, Lambda Layers
- Serialization: joblib, JSON

## License

Dataset: CC0 Public Domain. Code: MIT.

