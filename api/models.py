"""
Pydantic models for API request and response validation.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class TrainRequest(BaseModel):
    """Request model for training endpoint."""
    
    dataset_name: str = Field(
        ...,
        description="Name of the dataset file in S3",
        example="training_data.csv"
    )
    hyperparameters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Model hyperparameters",
        example={
            "n-estimators": 100,
            "max-depth": 10,
            "min-samples-split": 2
        }
    )
    wait: bool = Field(
        default=False,
        description="Whether to wait for training completion"
    )


class TrainResponse(BaseModel):
    """Response model for training endpoint."""
    
    job_name: str = Field(..., description="SageMaker training job name")
    status: str = Field(..., description="Training job status")
    message: str = Field(..., description="Status message")
    data_location: str = Field(..., description="S3 location of training data")
    timestamp: datetime = Field(default_factory=datetime.now)


class PredictRequest(BaseModel):
    """Request model for prediction endpoint."""
    
    features: List[float] = Field(
        ...,
        description="Feature values for prediction",
        example=[1.5, 2.3, 0.8, 1.2, 3.4, 2.1, 1.8, 0.9, 2.7, 1.3,
                 0.5, 1.9, 2.8, 1.1, 0.7, 2.5, 1.6, 3.2, 0.4, 2.0]
    )
    endpoint_name: Optional[str] = Field(
        default=None,
        description="SageMaker endpoint name (uses default if not provided)"
    )


class PredictResponse(BaseModel):
    """Response model for prediction endpoint."""
    
    prediction: int = Field(..., description="Predicted class")
    probability: Optional[List[float]] = Field(
        default=None,
        description="Class probabilities"
    )
    endpoint_name: str = Field(..., description="Endpoint used for prediction")
    timestamp: datetime = Field(default_factory=datetime.now)
    log_location: Optional[str] = Field(
        default=None,
        description="S3 location of prediction log"
    )


class JobStatusResponse(BaseModel):
    """Response model for job status endpoint."""
    
    job_name: str = Field(..., description="Training job name")
    status: str = Field(..., description="Current job status")
    message: str = Field(..., description="Status details")
    model_artifacts: Optional[str] = Field(
        default=None,
        description="S3 location of model artifacts (if completed)"
    )


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    
    status: str = Field(default="healthy", description="Service status")
    timestamp: datetime = Field(default_factory=datetime.now)
    aws_region: str = Field(..., description="AWS region")
    s3_bucket: str = Field(..., description="S3 bucket name")
    endpoint_name: str = Field(..., description="SageMaker endpoint name")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.now)
