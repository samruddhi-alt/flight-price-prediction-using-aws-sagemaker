import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_COLUMNS = ["airline", "source", "destination", "stops", "class"]
NUMERIC_COLUMNS = ["journey_day", "journey_month", "departure_hour", "departure_minute", "arrival_hour", "arrival_minute", "duration_hours", "duration_minutes"]


def preprocess_features() -> tuple:
    categorical = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore"))])
    numeric = Pipeline([("scale", StandardScaler())])
    transformer = ColumnTransformer([
        ("categorical", categorical, CATEGORICAL_COLUMNS),
        ("numeric", numeric, NUMERIC_COLUMNS),
    ])
    return transformer, CATEGORICAL_COLUMNS + NUMERIC_COLUMNS


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if "date_of_journey" in data:
        journey = pd.to_datetime(data["date_of_journey"], errors="coerce")
        data["journey_day"] = journey.dt.day
        data["journey_month"] = journey.dt.month
    if "dep_time" in data:
        dep = pd.to_datetime(data["dep_time"], format="%H:%M", errors="coerce")
        data["departure_hour"] = dep.dt.hour
        data["departure_minute"] = dep.dt.minute
    if "arrival_time" in data:
        arr = pd.to_datetime(data["arrival_time"], format="%H:%M", errors="coerce")
        data["arrival_hour"] = arr.dt.hour
        data["arrival_minute"] = arr.dt.minute
    if "duration" in data:
        duration = data["duration"].astype(str).str.extract(r"(?:(\d+)h)?\s*(?:(\d+)m)?")
        data["duration_hours"] = pd.to_numeric(duration[0], errors="coerce").fillna(0)
        data["duration_minutes"] = pd.to_numeric(duration[1], errors="coerce").fillna(0)
    return data
