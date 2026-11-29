import pandas as pd
import joblib

from preprocessing import engineer_features


class FlightPricePredictor:
    def __init__(self, model_path="models/xgb_model.joblib", preprocessor_path="models/preprocessor.joblib"):
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)

    def predict(self, record: dict) -> float:
        frame = engineer_features(pd.DataFrame([record]))
        features = frame.reindex(columns=self.preprocessor.feature_names_in_, fill_value=None)
        transformed = self.preprocessor.transform(features)
        return float(self.model.predict(transformed)[0])
