# Loan Risk

A FastAPI application for estimating loan default probability with the
selected XGBoost pipeline from the
[loan-risk model training workflow](https://github.com/facquah20/loan-risk/blob/main/ml/docs/model-training-and-evaluation.md).
The app loads the model from disk at startup and processes each submitted
application in memory only for its prediction. It does not use a database,
external prediction API, or browser storage. When hosted in the cloud, requests
are sent to the hosting provider; the app itself does not save or log submitted
application fields.

The bundled `models/xgboost__selected.joblib` is the selected pipeline from
that project. Its SHA-256 is checked before loading; replace it only with a
trusted artifact and set `LOAN_RISK_MODEL_PATH` and
`LOAN_RISK_MODEL_SHA256` to the local path and matching hash.

For field definitions, data roles, observed categories, and source cleaning
rules, see the [loan default data dictionary](docs/data-dictionary.md).

## Run locally

Python 3.11 or newer is required.

```shell
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The API documentation is at
<http://127.0.0.1:8000/docs>. Binding to `127.0.0.1` keeps the service on this
computer.

## Run with Docker

```shell
docker compose up --build
```

Open <http://127.0.0.1:8000>. The container runs as a non-root user and has a
read-only filesystem except for a temporary `/tmp` mount.

## Deploy to Render with GitHub Actions

The GitHub Actions workflow runs the unit tests, builds the Docker image, and
checks the running container. On a successful push to `main`, it triggers a
Render deploy for that exact commit.

1. Push this project to a GitHub repository with a `main` branch.
2. In Render, create a Blueprint instance from that repository and apply
   `render.yaml`. The service uses the repository's Dockerfile and has automatic
   deploys disabled so an untested push cannot deploy directly.
3. In the Render service settings, create a deploy hook.
4. In GitHub, add a repository Actions secret named
   `RENDER_DEPLOY_HOOK_URL` with the full deploy hook URL.
5. Push to `main`. Pull requests run tests and build checks but do not deploy.

The deploy hook is a secret; do not put it in the repository or workflow file.
Render needs to be connected to the same GitHub repository for the commit-ref
deploy request to work.

## Prediction API

`POST /api/predict` accepts the raw application fields used by the source
project's cleaning pipeline: borrower profile, employment, finances, loan
terms, credit history, and an optional application date. It normalizes text
categories and extracts the application year and month before calling the
fitted model. Numeric inputs are supplied as JSON numbers; `null` is accepted
for numeric fields the fitted model can impute.

The response includes the binary prediction (`1` = predicted default),
estimated default probability, and a plain-language risk label. The
classification follows the model's default 0.5 threshold.

## Important limitations

The source model was trained and evaluated using a synthetic dataset. Its
scores and predictions are not evidence of performance on real borrowers.
This tool is for demonstration and should not be used by itself to make lending
decisions.

Cloud deployment means application data travels to and is processed by the
hosting provider even though this app does not persist it. Review Render's
logging, access, and retention policies before accepting real financial or
personal data; do not treat in-memory processing as a guarantee that no
infrastructure metadata is retained.
