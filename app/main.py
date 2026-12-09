from __future__ import annotations

import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "app" / "static"
MODEL_PATH = Path(
    os.environ.get("LOAN_RISK_MODEL_PATH", ROOT / "models" / "xgboost__selected.joblib")
).expanduser()
MODEL_SHA256 = os.environ.get(
    "LOAN_RISK_MODEL_SHA256",
    "127d46328a910e7f209dcf4188c048acb8976358d4b5b0d6d1b200b8b0372c10",
).lower()

NUMERIC_FEATURES = (
    "age",
    "dependents",
    "years_employed",
    "monthly_income_ghs",
    "loan_amount_ghs",
    "loan_term_months",
    "interest_rate_pct",
    "credit_score",
    "previous_loans",
    "late_payments_12m",
    "existing_debt_ghs",
    "savings_balance_ghs",
    "application_year",
    "application_month",
)
CATEGORICAL_FEATURES = (
    "gender",
    "marital_status",
    "education",
    "employment_status",
    "region",
    "loan_purpose",
    "has_collateral",
    "owns_home",
    "application_channel",
)

CATEGORY_ALIASES = {
    "gender": {"m": "male", "f": "female"},
    "education": {
        "bachelors": "bachelor",
        "masters": "master",
        "highschool": "high school",
    },
    "employment_status": {"self employed": "self-employed"},
    "region": {"western region": "western"},
    "has_collateral": {"y": "yes", "n": "no"},
    "application_channel": {"mobile": "mobile app"},
}


class LoanApplication(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: float | None = Field(allow_inf_nan=False)
    gender: str
    marital_status: str
    dependents: float | None = Field(allow_inf_nan=False)
    education: str
    employment_status: str
    years_employed: float | None = Field(allow_inf_nan=False)
    region: str
    monthly_income_ghs: float | None = Field(allow_inf_nan=False)
    loan_purpose: str
    loan_amount_ghs: float | None = Field(allow_inf_nan=False)
    loan_term_months: float | None = Field(allow_inf_nan=False)
    interest_rate_pct: float | None = Field(allow_inf_nan=False)
    credit_score: float | None = Field(allow_inf_nan=False)
    previous_loans: float | None = Field(allow_inf_nan=False)
    late_payments_12m: float | None = Field(allow_inf_nan=False)
    existing_debt_ghs: float | None = Field(allow_inf_nan=False)
    has_collateral: str
    owns_home: str
    savings_balance_ghs: float | None = Field(allow_inf_nan=False)
    application_channel: str
    application_date: str | None = None


class PredictionResponse(BaseModel):
    prediction: Literal[0, 1]
    default_probability: float
    risk_label: str


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model() -> Any:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact was not found: {MODEL_PATH}")
    if len(MODEL_SHA256) != 64:
        raise ValueError("LOAN_RISK_MODEL_SHA256 must be a 64-character SHA-256 hash")
    actual_hash = _file_sha256(MODEL_PATH)
    if actual_hash != MODEL_SHA256:
        raise ValueError(
            f"Model checksum mismatch for {MODEL_PATH}: expected {MODEL_SHA256}, "
            f"got {actual_hash}"
        )
    return joblib.load(MODEL_PATH)


def _normalized_category(column: str, value: str) -> str | float:
    normalized = value.strip().casefold()
    if not normalized:
        return float("nan")
    return CATEGORY_ALIASES.get(column, {}).get(normalized, normalized)


def clean_application(application: LoanApplication) -> pd.DataFrame:
    """Convert raw application fields to the model's cleaned feature schema."""
    data = application.model_dump()
    cleaned = {
        column: _normalized_category(column, data[column])
        for column in CATEGORICAL_FEATURES
    }

    for column in NUMERIC_FEATURES:
        if column in {"application_year", "application_month"}:
            continue
        cleaned[column] = data[column]

    date_value = data["application_date"]
    parsed_date = pd.to_datetime(
        pd.Series([date_value], dtype="string"),
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    cleaned["application_year"] = float(parsed_date.dt.year.iloc[0]) if pd.notna(
        parsed_date.dt.year.iloc[0]
    ) else float("nan")
    cleaned["application_month"] = float(parsed_date.dt.month.iloc[0]) if pd.notna(
        parsed_date.dt.month.iloc[0]
    ) else float("nan")

    age = cleaned["age"]
    if age is not None and not 18 <= age <= 100:
        age = float("nan")
        cleaned["age"] = age
    years_employed = cleaned["years_employed"]
    if data["dependents"] is not None and data["dependents"] < 0:
        cleaned["dependents"] = float("nan")
    if years_employed is not None and (
        years_employed < 0
        or years_employed > 70
        or (age is not None and years_employed > age - 14)
    ):
        cleaned["years_employed"] = float("nan")

    for column in ("monthly_income_ghs", "existing_debt_ghs", "savings_balance_ghs"):
        if cleaned[column] is not None and cleaned[column] < 0:
            cleaned[column] = float("nan")
    if cleaned["loan_amount_ghs"] is not None and cleaned["loan_amount_ghs"] <= 0:
        cleaned["loan_amount_ghs"] = float("nan")
    if cleaned["loan_term_months"] is not None and cleaned["loan_term_months"] <= 0:
        cleaned["loan_term_months"] = float("nan")
    if cleaned["interest_rate_pct"] is not None and not 0 <= cleaned[
        "interest_rate_pct"
    ] <= 100:
        cleaned["interest_rate_pct"] = float("nan")
    if cleaned["credit_score"] is not None and not 300 <= cleaned["credit_score"] <= 850:
        cleaned["credit_score"] = float("nan")
    for column in ("previous_loans", "late_payments_12m"):
        if cleaned[column] is not None and cleaned[column] < 0:
            cleaned[column] = float("nan")

    return pd.DataFrame(
        [{column: cleaned[column] for column in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)}]
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model()
    yield


app = FastAPI(
    title="Loan Risk",
    description="Local-only loan default risk predictions.",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health(request: Request) -> dict[str, str]:
    if not hasattr(request.app.state, "model"):
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ready"}


@app.post("/api/predict", response_model=PredictionResponse)
def predict(application: LoanApplication, request: Request) -> PredictionResponse:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    features = clean_application(application)
    prediction = int(model.predict(features)[0])
    classes = list(model.classes_)
    try:
        default_class_index = classes.index(1)
    except ValueError as exc:
        raise RuntimeError("Model does not contain the expected default class (1)") from exc
    default_probability = float(
        model.predict_proba(features)[0][default_class_index]
    )
    return PredictionResponse(
        prediction=prediction,
        default_probability=default_probability,
        risk_label="Higher predicted default risk"
        if prediction == 1
        else "Lower predicted default risk",
    )
