import os
import streamlit as st
import pandas as pd
from src.predictor import FlightPricePredictor

st.set_page_config(page_title="Flight Price Prediction", page_icon="✈️", layout="wide")
st.title("✈️ Flight Price Prediction")
st.caption("XGBoost + Scikit-learn + AWS SageMaker")

col1, col2 = st.columns(2)
with col1:
    airline = st.selectbox("Airline", ["IndiGo", "Air India", "Jet Airways", "SpiceJet", "Vistara", "Multiple carriers"])
    source = st.selectbox("Source", ["Delhi", "Kolkata", "Mumbai", "Chennai", "Bangalore"])
    destination = st.selectbox("Destination", ["Cochin", "Delhi", "New Delhi", "Hyderabad", "Kolkata", "Banglore"])
    stops = st.selectbox("Stops", ["0", "1", "2", "3", "4"])
with col2:
    journey_date = st.date_input("Journey date")
    departure = st.time_input("Departure time")
    arrival = st.time_input("Arrival time")
    flight_class = st.selectbox("Class", ["Economy", "Business"])

if st.button("Predict fare", type="primary"):
    duration_minutes = (arrival.hour * 60 + arrival.minute) - (departure.hour * 60 + departure.minute)
    if duration_minutes < 0:
        duration_minutes += 24 * 60
    record = {
        "airline": airline,
        "source": source,
        "destination": destination,
        "stops": stops,
        "class": flight_class,
        "date_of_journey": journey_date.strftime("%d/%m/%Y"),
        "dep_time": departure.strftime("%H:%M"),
        "arrival_time": arrival.strftime("%H:%M"),
        "duration": f"{duration_minutes // 60}h {duration_minutes % 60}m",
    }
    try:
        predictor = FlightPricePredictor()
        price = predictor.predict(record)
        st.success(f"Estimated fare: ₹{price:,.2f}")
    except Exception as exc:
        st.error(f"Model not available. Train the model first. {exc}")
