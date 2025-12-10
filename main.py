from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

app = FastAPI(
    title="Car Price Predictor API",
    description="Predict car prices using Random Forest model",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to ["http://localhost:5173"] in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
model = joblib.load('random_forest_model.pkl')

class CarPredictionRequest(BaseModel):
        type: str
        marque: str
        modele: str
        kilométrage: float  # Change from kilometrage
        puissance: float
        mise_en_circulation: float  # Change from annee
        energie: str
        boite_vitesse: str

class CarPredictionResponse(BaseModel):
        predicted_price: float
        message: str


@app.post("/predict", response_model=CarPredictionResponse)
async def predict_car_price(car: CarPredictionRequest):
    try :
        input_data = pd.DataFrame({
            'Type_Occasion': [1 if car.type.lower() == 'occasion' else 0],
            'Kilométrage': [car.kilométrage],
            'Puissance': [car.puissance],
            'Mise_en_circulation': [car.mise_en_circulation],
        })
        feature_columns = model.feature_names_in_
        for col in feature_columns:
            if col not in input_data.columns:
                input_data[col] = 0
        for col in feature_columns:
            if col.startswith('Marque_'):
                if car.marque.lower() in col.lower():
                    input_data[col] = 1
            elif col.startswith('Modèle_'):
                if car.modele.lower() in col.lower():
                    input_data[col] = 1
            elif col.startswith('Energie_'):
                if car.energie.lower() in col.lower():
                    input_data[col] = 1
            elif col.startswith('Boite_vitesse_'):
                if car.boite_vitesse.lower() in col.lower():
                    input_data[col] = 1
        input_data = input_data[feature_columns]
        predicted_price = model.predict(input_data)[0]
        return CarPredictionResponse(
        predicted_price=round(max(0, predicted_price), 2),
        message=f"Predicted price for {car.marque} {car.modele}: {predicted_price:.2f} DT"
)   
    except Exception as e:
        return CarPredictionResponse(
            predicted_price=0,
            message=f"Error: {str(e)}"
        )
    
