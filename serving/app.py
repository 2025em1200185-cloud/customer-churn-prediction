
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts whether a telecom customer is likely to churn",
    version="1.0"
)

# Load the saved model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "churn_model.joblib"
)

try:
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]
    model_name = artifact["model_name"]
    model_loaded = True

except Exception:
    pipeline = None
    threshold = None
    model_name = None
    model_loaded = False


# Input validation
class CustomerInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: Optional[float] = None


@app.get("/health")
def health():
    return {
        "status": "healthy" if model_loaded else "unavailable",
        "model_loaded": model_loaded
    }


@app.post("/predict")
def predict(customer: CustomerInput):

    if not model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable"
        )

    try:
        customer_data = pd.DataFrame(
            [customer.model_dump()]
        )

        probability = float(
            pipeline.predict_proba(customer_data)[0][1]
        )

        prediction = int(probability >= threshold)

        return {
            "model": model_name,
            "churn_probability": round(probability, 4),
            "threshold": round(threshold, 4),
            "prediction": prediction,
            "result": (
                "Likely to churn"
                if prediction == 1
                else "Not likely to churn"
            )
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be completed"
        )
