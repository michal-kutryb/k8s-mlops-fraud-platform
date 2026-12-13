import csv
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Fraud Detection MLOps API", version="1.0.0")

MODEL_PATH = "model.pkl"
LOG_PATH = "production_logs.csv"
model = None

class Transaction(BaseModel):
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)

@app.get("/healthz")
def healthz():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready"}

@app.post("/predict")
def predict(tx: Transaction):
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")

    tx_dict = tx.model_dump()
    df = pd.DataFrame([tx_dict])

    prob = float(model.predict_proba(df)[0][1])
    prediction = int(prob >= 0.5)

    file_exists = os.path.isfile(LOG_PATH)
    with open(LOG_PATH, mode="a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tx_dict.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(tx_dict)

    return {
        "is_fraud": prediction,
        "fraud_probability": round(prob, 4),
        "model_version": "v1.0.0"
    }