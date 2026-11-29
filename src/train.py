import argparse
import joblib
import os
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from preprocessing import engineer_features, preprocess_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/flight_data.csv")
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    data = engineer_features(data)
    target_column = "price" if "price" in data else "fare"
    X = data.drop(columns=[target_column])
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    transformer, _ = preprocess_features()

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        objective="reg:squarederror",
    )

    X_train_t = transformer.fit_transform(X_train)
    X_test_t = transformer.transform(X_test)
    model.fit(X_train_t, y_train)

    predictions = model.predict(X_test_t)
    print(f"R2: {r2_score(y_test, predictions):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(transformer, os.path.join(args.model_dir, "preprocessor.joblib"))
    joblib.dump(model, os.path.join(args.model_dir, "xgb_model.joblib"))


if __name__ == "__main__":
    main()
