# Flight Price Prediction Using AWS SageMaker

A complete end-to-end flight fare prediction project using **XGBoost**, **Scikit-learn**, **Streamlit**, AWS **SageMaker**, and a FastAPI API.

## Features

- R²-oriented XGBoost regression model
- Reusable Scikit-learn preprocessing pipeline
- Streamlit web interface
- FastAPI REST endpoint
- SageMaker deployment utilities
- Docker support
- AWS SDK integration

## Project Structure

```text
app.py                    Streamlit application
src/train.py              Local XGBoost training
src/predictor.py          Shared inference class
src/preprocessing.py      Feature engineering and preprocessing
src/api.py                FastAPI REST API
src/deploy_sagemaker.py   SageMaker deployment utility
src/aws_client.py         SageMaker Runtime client
Dockerfile                Streamlit container
Dockerfile.api            API container
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Do not commit `.env` or AWS credentials. Configure credentials using IAM roles, AWS profiles, or environment variables.

## Dataset

Place your training CSV at `data/raw/flight_data.csv`. The local trainer expects a `price` or `fare` target column and supports `date_of_journey`, `dep_time`, `arrival_time`, and `duration` fields.

```bash
python src/train.py --data data/raw/flight_data.csv --model-dir models
```

## Run Streamlit

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

## Run the API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

API documentation is available at `http://localhost:8000/docs`.

## Docker

```bash
docker build -t flight-price-app -f Dockerfile .
docker run --rm -p 8501:8501 flight-price-app
```

```bash
docker build -t flight-price-api -f Dockerfile.api .
docker run --rm -p 8000:8000 flight-price-api
```

## AWS SageMaker

Install SageMaker dependencies and configure AWS credentials:

```bash
pip install -r requirements-sagemaker.txt
aws configure
export SAGEMAKER_ROLE_ARN=arn:aws:iam::<account-id>:role/<sagemaker-role>
python src/deploy_sagemaker.py --bucket <s3-bucket> --region us-east-1
```

Upload training data to `s3://<s3-bucket>/flight/train/` before deployment.

## Tests

```bash
pytest
```

## Security

- Never commit AWS access keys.
- Prefer temporary credentials or IAM roles.
- Restrict S3 and SageMaker IAM permissions to required resources.
