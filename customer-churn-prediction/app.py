"""FastAPI inference service. Train the model with `python train.py` first."""
import json
from pathlib import Path
from typing import Optional
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
META_PATH = ROOT / "models" / "metadata.json"

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0",
              description="Returns churn probability and a threshold-based prediction.")
model = None
threshold = 0.5

class CustomerInput(BaseModel):
    gender: Optional[str] = None
    SeniorCitizen: Optional[int] = Field(default=None, ge=0, le=1)
    Partner: Optional[str] = None
    Dependents: Optional[str] = None
    tenure: Optional[float] = Field(default=None, ge=0)
    PhoneService: Optional[str] = None
    InternetService: Optional[str] = None
    Contract: Optional[str] = None
    PaperlessBilling: Optional[str] = None
    PaymentMethod: Optional[str] = None
    MonthlyCharges: Optional[float] = Field(default=None, ge=0)
    TotalCharges: Optional[float] = Field(default=None, ge=0)

@app.on_event("startup")
def load_artifacts():
    global model, threshold
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        if META_PATH.exists():
            threshold = float(json.loads(META_PATH.read_text()).get("decision_threshold", 0.5))

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(customer: CustomerInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run python train.py first.")
    row = pd.DataFrame([customer.model_dump()])
    try:
        probability = float(model.predict_proba(row)[0, 1])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not process customer data: {exc}")
    return {"churn_probability": round(probability, 6),
            "churn_prediction": int(probability >= threshold),
            "decision_threshold": round(threshold, 4)}
