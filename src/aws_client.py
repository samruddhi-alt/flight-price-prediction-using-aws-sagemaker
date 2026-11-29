import boto3
import os

region = os.getenv("AWS_REGION", "us-east-1")
endpoint = os.getenv("SAGEMAKER_ENDPOINT_NAME", "flight-price-predictor")
runtime = boto3.client("sagemaker-runtime", region_name=region)


def invoke_endpoint(csv_payload: str):
    response = runtime.invoke_endpoint(
        EndpointName=endpoint,
        ContentType="text/csv",
        Accept="text/csv",
        Body=csv_payload,
    )
    return response["Body"].read().decode("utf-8")
