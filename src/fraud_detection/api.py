from functools import lru_cache

from fastapi import FastAPI
from pydantic import BaseModel, Field

from fraud_detection.explain import explain_transaction
from fraud_detection.nvidia_api import (
    load_context,
    predict_transaction,
)

app = FastAPI(
    title="ATHAR Fraud Detection API",
    description="Bank transaction fraud detection using NVIDIA Kumo Tabular.",
    version="1.0.0",
)


class Transaction(BaseModel):
    step: int = Field(ge=1, le=744)
    type: str
    amount: float = Field(ge=0)
    oldbalanceOrg: float = Field(ge=0)
    newbalanceOrig: float = Field(ge=0)
    oldbalanceDest: float = Field(ge=0)
    newbalanceDest: float = Field(ge=0)


@lru_cache(maxsize=1)
def get_context():
    return load_context()


@app.post("/predict")
def predict(transaction: Transaction):
    transaction_data = transaction.model_dump()

    result = predict_transaction(
        transaction_data,
        get_context(),
    )

    explanation = None

    if result["is_fraud"]:
        explanation = explain_transaction(
            transaction_data,
            result["fraud_probability"],
            result["threshold"],
        )

    return {
        "transaction": transaction_data,
        "fraud_probability": result["fraud_probability"],
        "is_fraud": result["is_fraud"],
        "alert": result["alert"],
        "threshold": result["threshold"],
        "model": result["model"],
        "explanation": explanation["explanation"] if explanation else None,
        "explanation_source": explanation["explanation_source"] if explanation else None,
    }
