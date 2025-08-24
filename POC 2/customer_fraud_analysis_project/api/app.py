from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from src.model import FraudModel

# Initialize API app
app = FastAPI(title="Fake Order Detection API", version="1.0")

# Load your model
model = FraudModel()

# Input schema for validation
class OrderData(BaseModel):
    customer_id: int
    order_id: int
    amount: float
    location: str
    payment_method: str
    # Add any other fields that your model expects

@app.get("/")
def home():
    return {"message": "Fake Order Detection API is running!"}

@app.post("/predict")
def predict_order(order: OrderData):
    # Convert incoming JSON to DataFrame
    df = pd.DataFrame([order.dict()])
    prediction = model.predict(df)
    return {"fraud_prediction": prediction.to_dict(orient="records")}
