from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Student Performance Predictor")

# load the best model (ridge regression)
model = joblib.load("ridge.joblib")

class studentInput(BaseModel):
    school: int
    sex: int
    age: int
    address: int
    famsize: int
    Pstatus: int
    Medu: int
    Fedu: int
    Mjob: int
    Fjob: int
    reason: int
    guardian: int
    traveltime: int
    studytime: int
    failures: int
    schoolsup: int
    famsup: int
    paid: int
    activities: int
    nursery: int
    higher: int
    internet: int
    romantic: int
    famrel: int
    freetime: int
    goout: int
    Dalc: int
    Walc: int
    health: int
    absences: int
    G1: int
    G2: int

@app.get("/")
def home():
    # redirect to docs page automatically
    return RedirectResponse(url="/docs")

@app.post("/predict")
def predict(data: studentInput):
    # convert input to dataframe with correct feature names
    inputDf = pd.DataFrame([data.model_dump()])

    # make prediction
    prediction = model.predict(inputDf)[0]

    return {
        "predictedG3": round(float(prediction), 1),
        "message": f"Predicted final grade: {round(float(prediction), 1)} out of 20"
    }