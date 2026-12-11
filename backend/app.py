from __future__ import annotations

import pickle
import os
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field


ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "outputs" / "models" / "best_model.pkl"
FEATURE_COLUMNS = [
    "age",
    "male",
    "education",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
]

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Trained model artifact not found: {MODEL_PATH}")

with MODEL_PATH.open("rb") as model_file:
    model = pickle.load(model_file)

expected_features = list(model.named_steps["preprocessor"].feature_names_in_)
if set(expected_features) != set(FEATURE_COLUMNS):
    raise ValueError(
        "The trained model's input features do not match the prediction request schema. "
        f"Expected model features: {expected_features}"
    )

app = FastAPI(
    title="Cardiovascular Risk Prediction API",
    description=(
        "Predicts the model-estimated probability of TenYearCHD. "
        "Risk bands are demo thresholds, not clinically validated categories."
    ),
    version="1.0.0",
)
allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=0, le=120, description="Age in years")
    male: Literal[0, 1]
    education: int | None = Field(default=None, ge=1, le=4)
    currentSmoker: Literal[0, 1] | None = None
    cigsPerDay: float | None = Field(default=None, ge=0)
    BPMeds: Literal[0, 1] | None = None
    prevalentStroke: Literal[0, 1] | None = None
    prevalentHyp: Literal[0, 1] | None = None
    diabetes: Literal[0, 1] | None = None
    totChol: float | None = Field(default=None, ge=0)
    sysBP: float | None = Field(default=None, ge=0)
    diaBP: float | None = Field(default=None, ge=0)
    BMI: float | None = Field(default=None, ge=0)
    heartRate: float | None = Field(default=None, ge=0)
    glucose: float | None = Field(default=None, ge=0)


class PredictionResponse(BaseModel):
    risk_percentage: float
    risk_level: Literal["Low", "Medium", "High"]


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    """Return model-estimated 10-year CHD risk and a demo risk band."""
    features = request.model_dump()
    input_data = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    probability = float(model.predict_proba(input_data)[0, 1])

    if probability < 0.10:
        risk_level = "Low"
    elif probability < 0.20:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return PredictionResponse(
        risk_percentage=probability * 100,
        risk_level=risk_level,
    )
