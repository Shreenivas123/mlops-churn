"""
FastAPI service that serves the churn model.
Loads the joblib artifact produced by train.py at startup (baked into
the Docker image, or mounted from a PVC / model store in production).
Set MODEL_PATH env var to override the default location.
"""
import os
import joblib
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

ml_model = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")
    ml_model["pipeline"] = joblib.load(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}")
    yield
    ml_model.clear()


app = FastAPI(title="Churn Prediction API", version="1.0.0", lifespan=lifespan)


class ChurnRequest(BaseModel):
    tenure_months: int = Field(ge=0, le=120, example=12)
    monthly_charges: float = Field(ge=0, example=65.5)
    total_charges: float = Field(ge=0, example=780.0)
    contract_type: str = Field(example="month-to-month")
    tech_support: int = Field(ge=0, le=1, example=0)
    num_support_tickets: int = Field(ge=0, example=2)
    payment_delay_days: int = Field(ge=0, example=1)
    is_senior: int = Field(ge=0, le=1, example=0)


class ChurnResponse(BaseModel):
    churn_prediction: int
    churn_probability: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in ml_model}


@app.get("/")
def root():
    return {"message": "Churn Prediction API. POST to /predict. See /docs for schema."}


@app.post("/predict", response_model=ChurnResponse)
def predict(payload: ChurnRequest):
    if "pipeline" not in ml_model:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([payload.model_dump()])
    valid_contracts = {"month-to-month", "one_year", "two_year"}
    if payload.contract_type not in valid_contracts:
        raise HTTPException(status_code=422, detail=f"contract_type must be one of {valid_contracts}")

    proba = ml_model["pipeline"].predict_proba(df)[0, 1]
    pred = int(proba >= 0.5)
    return ChurnResponse(churn_prediction=pred, churn_probability=round(float(proba), 4))
