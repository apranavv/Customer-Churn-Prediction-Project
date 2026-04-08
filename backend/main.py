"""
backend/main.py — FastAPI backend for Telco Customer Churn Prediction.

Run:
    uvicorn backend.main:app --reload --port 8000
"""

import logging
import os
import sys

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure project root on path so utils can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.preprocessing import transform_single

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load model artifacts on startup
# ---------------------------------------------------------------------------

ARTIFACT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "churn_artifacts.pkl"
)

artifacts: dict = {}


def load_artifacts() -> None:
    global artifacts
    if not os.path.exists(ARTIFACT_PATH):
        logger.warning(
            "Model artifacts not found at '%s'. "
            "Run train.py first to generate the model.",
            ARTIFACT_PATH,
        )
        return
    artifacts = joblib.load(ARTIFACT_PATH)
    logger.info(
        "Loaded model: %s (AUC=%.4f)",
        artifacts.get("best_model_name", "unknown"),
        artifacts.get("metrics", {}).get("roc_auc", 0.0),
    )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a telecom customer will churn.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    load_artifacts()


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class CustomerInput(BaseModel):
    """All fields from the Telco dataset (customerID excluded)."""
    gender: str = Field(..., example="Male", description="Male or Female")
    SeniorCitizen: int = Field(..., example=0, description="0 or 1")
    Partner: str = Field(..., example="Yes")
    Dependents: str = Field(..., example="No")
    tenure: int = Field(..., example=24, description="Months with company")
    PhoneService: str = Field(..., example="Yes")
    MultipleLines: str = Field(..., example="No phone service")
    InternetService: str = Field(..., example="Fiber optic")
    OnlineSecurity: str = Field(..., example="No")
    OnlineBackup: str = Field(..., example="Yes")
    DeviceProtection: str = Field(..., example="No")
    TechSupport: str = Field(..., example="No")
    StreamingTV: str = Field(..., example="No")
    StreamingMovies: str = Field(..., example="No")
    Contract: str = Field(..., example="Month-to-month")
    PaperlessBilling: str = Field(..., example="Yes")
    PaymentMethod: str = Field(..., example="Electronic check")
    MonthlyCharges: float = Field(..., example=70.35)
    TotalCharges: float = Field(..., example=1685.0)


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    risk_level: str
    model_used: str


# ---------------------------------------------------------------------------
# Risk level helper
# ---------------------------------------------------------------------------

def get_risk_level(probability: float) -> str:
    if probability >= 0.7:
        return "High"
    elif probability >= 0.4:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Health"])
def health_check() -> dict:
    """Returns API status and loaded model info."""
    model_loaded = bool(artifacts)
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_name": artifacts.get("best_model_name", "none"),
        "model_auc": round(artifacts.get("metrics", {}).get("roc_auc", 0.0), 4),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerInput) -> PredictionResponse:
    """
    Predict churn for a single customer.

    Returns:
    - churn_prediction: 0 (no churn) or 1 (churn)
    - churn_probability: probability of churn [0, 1]
    - risk_level: Low / Medium / High
    - model_used: name of the model that made the prediction
    """
    if not artifacts:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run train.py first to train and save the model.",
        )

    try:
        customer_dict = customer.model_dump()
        X = transform_single(
            customer_dict,
            artifacts["label_encoders"],
            artifacts["scaler"],
            artifacts["feature_names"],
        )
        model = artifacts["model"]
        churn_prob = float(model.predict_proba(X)[0, 1])
        churn_pred = int(churn_prob >= 0.5)
        risk = get_risk_level(churn_prob)

        logger.info(
            "Prediction: churn=%d prob=%.4f risk=%s model=%s",
            churn_pred, churn_prob, risk, artifacts["best_model_name"],
        )

        return PredictionResponse(
            churn_prediction=churn_pred,
            churn_probability=round(churn_prob, 4),
            risk_level=risk,
            model_used=artifacts["best_model_name"],
        )

    except Exception as exc:
        logger.exception("Prediction error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/model-info", tags=["Model"])
def model_info() -> dict:
    """Returns metadata about the trained model."""
    if not artifacts:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {
        "model_name": artifacts["best_model_name"],
        "metrics": artifacts["metrics"],
        "feature_count": len(artifacts["feature_names"]),
        "top_features": artifacts["feature_names"][:10],
    }
