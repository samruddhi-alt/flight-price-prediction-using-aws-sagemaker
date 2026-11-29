from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Flight Price Prediction API", version="1.0.0")


class FlightRequest(BaseModel):
    airline: str
    source: str
    destination: str
    stops: str
    flight_class: str = Field(alias="class")
    date_of_journey: str
    dep_time: str
    arrival_time: str
    duration: str

    class Config:
        populate_by_name = True


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(request: FlightRequest):
    try:
        from src.predictor import FlightPricePredictor
        predictor = FlightPricePredictor()
        record = request.model_dump(by_alias=True)
        price = predictor.predict(record)
        return {"predicted_price": round(price, 2), "currency": "INR"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
