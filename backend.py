from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="UFO Sighting Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement du modèle de prédiction UFO
try:
    model = pickle.load(open("ufo-model.pkl", "rb"))
    print("✅ UFO Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

class UFOInput(BaseModel):
    seconds: float
    latitude: float
    longitude: float

@app.get("/")
def index():
    return {"status": "online", "model_loaded": model is not None}

@app.post("/predict")
def predict_ufo(data: UFOInput):
    if model is None:
        return {"error": "Model not loaded on backend"}
    
    # Prédire le pays
    prediction = model.predict([[data.seconds, data.latitude, data.longitude]])
    
    # Encodage officiel : ["Australia", "Canada", "Germany", "UK", "US"]
    countries = ["Australia", "Canada", "Germany", "UK", "US"]
    
    output_idx = int(prediction[0])
    if 0 <= output_idx < len(countries):
        country_name = countries[output_idx]
    else:
        country_name = "Unknown"
        
    return {"country": country_name, "class_idx": output_idx}
