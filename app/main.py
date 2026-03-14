from fastapi import FastAPI
import torch
import numpy as np
from pydantic import BaseModel

from app.model import BreastCancerNN

app = FastAPI()

# -------- SCHEMA --------
class CancerInput(BaseModel):
    features: list


# -------- CARGAR MODELO --------
model = BreastCancerNN()
model.load_state_dict(torch.load("breast_cancer_model.pth"))
model.eval()


# -------- ROOT --------
@app.get("/")
def root():
    return {"message": "Breast Cancer Detection API is running"}


# -------- PREDICCION --------
@app.post("/predict")
def predict(data: CancerInput):

    x = torch.tensor(data.features, dtype=torch.float32)

    with torch.no_grad():
        output = model(x)

    probability = torch.sigmoid(output)

    result = probability.numpy().tolist()

    return {"prediction": result}
