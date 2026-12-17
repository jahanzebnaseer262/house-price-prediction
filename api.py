
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "final_extra_trees_model.joblib"
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)


# ==========================================
# 3. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="House Price Prediction API",
    description="API for predicting property prices in Pakistan",
    version="1.0.0"
)


# ==========================================
# 4. REQUEST MODEL
# ==========================================

class PropertyData(BaseModel):

    property_type: str
    city: str
    location_grouped: str

    latitude: float
    longitude: float

    bedrooms: int = Field(ge=0)
    baths: int = Field(ge=0)

    area_in_marla: float = Field(gt=0)


# ==========================================
# 5. RESPONSE MODEL
# ==========================================

class PredictionResponse(BaseModel):

    predicted_price: float
    currency: str


# ==========================================
# 6. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "message": "House Price Prediction API is running!",
        "status": "success"
    }


# ==========================================
# 7. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model": "loaded"
    }


# ==========================================
# 8. PREDICTION ENDPOINT
# ==========================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_price(property: PropertyData):

    try:

        property_data = property.model_dump()

        input_data = pd.DataFrame([property_data])

        predicted_price = model.predict(input_data)[0]

        return {
            "predicted_price": round(float(predicted_price), 2),
            "currency": "PKR"
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )
