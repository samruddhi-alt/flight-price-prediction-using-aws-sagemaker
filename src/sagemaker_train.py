import argparse
import joblib
import os
import pandas as pd
import xgboost as xgb


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "xgboost_model.joblib"))


def input_fn(request_body, request_content_type):
    if request_content_type != "text/csv":
        raise ValueError("Unsupported content type")
    from io import StringIO
    return pd.read_csv(StringIO(request_body), header=None)


def predict_fn(input_data, model):
    return model.predict(input_data)


def output_fn(prediction, accept):
    return ",".join(str(value) for value in prediction)
