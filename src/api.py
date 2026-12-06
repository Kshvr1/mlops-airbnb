import os
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_PATH", "/app/artifacts/model.pkl"))
model = None

app = FastAPI(title="Inside Airbnb Price Prediction API")

class ListingFeatures(BaseModel):
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    accommodates: Optional[int] = None
    bathrooms: Optional[float] = None
    bedrooms: Optional[float] = None
    beds: Optional[float] = None
    minimum_nights: Optional[int] = None
    neighbourhood_cleansed: Optional[str] = None
    property_type: Optional[str] = None
    room_type: Optional[str] = None

@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Модель не найдена по пути {MODEL_PATH}")
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(features: ListingFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    df = pd.DataFrame([features.model_dump()])
    prediction = model.predict(df)
    return {"predicted_price": round(float(prediction[0]), 2)}
