import argparse
import os
from sagemaker import get_execution_role
from sagemaker.xgboost.estimator import XGBoost


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--instance", default="ml.m5.large")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()

    role = os.getenv("SAGEMAKER_ROLE_ARN") or get_execution_role()
    estimator = XGBoost(
        entry_point="src/sagemaker_train.py",
        role=role,
        instance_count=1,
        instance_type=args.instance,
        framework_version="1.7-1",
        py_version="py3",
        hyperparameters={"n-estimators": 400, "max-depth": 7, "learning-rate": 0.05},
    )
    estimator.fit({"train": f"s3://{args.bucket}/flight/train"})
    predictor = estimator.deploy(initial_instance_count=1, instance_type=args.instance)
    print("Endpoint deployed:", predictor.endpoint_name)


if __name__ == "__main__":
    main()
