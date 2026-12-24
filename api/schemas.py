"""Pydantic request and response schemas for the Churn Prediction API."""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field


class CustomerFeatures(BaseModel):
    """Input features for a single telco customer."""

    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(..., ge=0, le=120, description="Months with the company")
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, le=500.0)
    TotalCharges: float = Field(..., ge=0.0)


class PredictionResponse(BaseModel):
    """Structured churn prediction response."""

    churn_probability: float = Field(..., ge=0.0, le=1.0)
    risk_band: Literal["low", "medium", "high"]
    top_risk_factors: List[str]
    model_name: str


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_loaded: bool
    model_name: str | None = None
