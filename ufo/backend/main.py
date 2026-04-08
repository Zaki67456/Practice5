import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="UFO Sighting Country Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and label encoder at startup
with open("ufo_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("ufo_label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

print("UFO model and label encoder loaded.")
print("Known countries:", label_encoder.classes_.tolist())


class SightingInput(BaseModel):
    seconds: float      # Duration of sighting in seconds
    latitude: float
    longitude: float


@app.get("/")
def root():
    return {
        "message": "UFO Country Predictor API is running",
        "countries": label_encoder.classes_.tolist(),
    }


@app.post("/predict")
def predict(data: SightingInput):
    if data.seconds <= 0:
        raise HTTPException(status_code=422, detail="Duration must be positive.")
    if not (-90 <= data.latitude <= 90):
        raise HTTPException(status_code=422, detail="Latitude must be between -90 and 90.")
    if not (-180 <= data.longitude <= 180):
        raise HTTPException(status_code=422, detail="Longitude must be between -180 and 180.")

    X = np.array([[data.seconds, data.latitude, data.longitude]])
    prediction_encoded = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    country = label_encoder.inverse_transform([prediction_encoded])[0]
    confidence = float(probabilities[prediction_encoded])

    # All country probabilities
    all_probs = [
        {"country": label_encoder.classes_[i], "probability": float(probabilities[i])}
        for i in np.argsort(probabilities)[::-1]
    ]

    return {
        "country": country,
        "confidence": confidence,
        "all_probabilities": all_probs,
    }
