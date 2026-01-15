"""
FastAPI REST API for AWS ML Pipeline.
Provides endpoints for training, prediction, and status monitoring.
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
import json
import logging
from pathlib import Path
from datetime import datetime

from config.settings import settings
from api.models import (
    TrainRequest, TrainResponse,
    PredictRequest, PredictResponse,
    JobStatusResponse, HealthResponse, ErrorResponse
)
from api.logger import prediction_logger
from data.generate_data import generate_classification_dataset, save_dataset
from data.s3_manager import s3_manager
from training.sagemaker_launcher import SageMakerTrainingLauncher
from utils.aws_helpers import (
    get_sagemaker_runtime_client,
    check_endpoint_status,
    check_training_job_status,
    verify_aws_credentials,
    verify_s3_bucket_access
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description="End-to-end ML Pipeline with AWS SageMaker, S3, and EC2"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    """Run startup checks."""
    logger.info("="*60)
    logger.info("Starting AWS ML Pipeline API")
    logger.info("="*60)
    logger.info(f"API Version: {settings.api_version}")
    logger.info(f"AWS Region: {settings.aws_region}")
    logger.info(f"S3 Bucket: {settings.s3_bucket_name}")
    logger.info(f"SageMaker Endpoint: {settings.sagemaker_endpoint_name}")
    
    # Verify AWS credentials
    if verify_aws_credentials():
        logger.info("✓ AWS credentials verified")
    else:
        logger.warning("✗ AWS credentials verification failed")
    
    # Verify S3 bucket access
    if verify_s3_bucket_access():
        logger.info("✓ S3 bucket access verified")
    else:
        logger.warning("✗ S3 bucket access verification failed")
    
    logger.info("="*60)


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint with basic information."""
    return HealthResponse(
        status="healthy",
        aws_region=settings.aws_region,
        s3_bucket=settings.s3_bucket_name,
        endpoint_name=settings.sagemaker_endpoint_name
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    Returns the current status of the API and AWS configuration.
    """
    return HealthResponse(
        status="healthy",
        aws_region=settings.aws_region,
        s3_bucket=settings.s3_bucket_name,
        endpoint_name=settings.sagemaker_endpoint_name
    )


@app.post("/train", response_model=TrainResponse)
async def train_model(request: TrainRequest, background_tasks: BackgroundTasks):
    """
    Launch a SageMaker training job.
    
    This endpoint:
    1. Verifies the dataset exists in S3 (or generates one if needed)
    2. Launches a SageMaker training job
    3. Returns the job name and status
    
    Args:
        request: Training request with dataset name and hyperparameters
    
    Returns:
        Training job information
    """
    try:
        logger.info(f"Received training request for dataset: {request.dataset_name}")
        
        # Check if dataset exists in S3, if not generate and upload
        data_s3_uri = settings.get_s3_data_path(request.dataset_name)
        
        # For demo purposes, generate dataset if it doesn't exist locally
        local_data_path = settings.data_dir / request.dataset_name
        if not local_data_path.exists():
            logger.info("Dataset not found locally, generating synthetic dataset...")
            df = generate_classification_dataset()
            local_data_path = save_dataset(df, request.dataset_name)
        
        # Upload to S3
        logger.info(f"Uploading dataset to S3: {data_s3_uri}")
        s3_uri = s3_manager.upload_data_file(local_data_path, request.dataset_name)
        
        if not s3_uri:
            raise HTTPException(
                status_code=500,
                detail="Failed to upload dataset to S3"
            )
        
        logger.info(f"Dataset uploaded successfully: {s3_uri}")
        
        # Launch training job
        launcher = SageMakerTrainingLauncher()
        job_name = launcher.launch_training_job(
            data_s3_uri=s3_uri,
            hyperparameters=request.hyperparameters,
            wait=request.wait
        )
        
        # Get initial status
        status = launcher.get_job_status(job_name)
        
        return TrainResponse(
            job_name=job_name,
            status=status or "InProgress",
            message=f"Training job launched successfully. Job name: {job_name}",
            data_location=s3_uri
        )
        
    except Exception as e:
        logger.error(f"Training request failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Training failed: {str(e)}"
        )


@app.get("/status/{job_name}", response_model=JobStatusResponse)
async def get_training_status(job_name: str):
    """
    Get the status of a training job.
    
    Args:
        job_name: SageMaker training job name
    
    Returns:
        Job status information
    """
    try:
        status = check_training_job_status(job_name)
        
        if status is None:
            raise HTTPException(
                status_code=404,
                detail=f"Training job '{job_name}' not found"
            )
        
        # Get model artifacts if completed
        model_artifacts = None
        if status == "Completed":
            launcher = SageMakerTrainingLauncher()
            model_artifacts = launcher.get_model_artifacts(job_name)
        
        return JobStatusResponse(
            job_name=job_name,
            status=status,
            message=f"Training job status: {status}",
            model_artifacts=model_artifacts
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get training status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get status: {str(e)}"
        )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest, background_tasks: BackgroundTasks):
    """
    Make predictions using the SageMaker endpoint.
    
    This endpoint:
    1. Validates input features
    2. Invokes the SageMaker endpoint
    3. Logs the prediction to S3
    4. Returns the prediction result
    
    Args:
        request: Prediction request with features
    
    Returns:
        Prediction result
    """
    try:
        # Determine endpoint name
        endpoint_name = request.endpoint_name or settings.sagemaker_endpoint_name
        
        logger.info(f"Received prediction request for endpoint: {endpoint_name}")
        logger.info(f"Features: {request.features}")
        
        # Check endpoint status
        endpoint_status = check_endpoint_status(endpoint_name)
        if endpoint_status is None:
            raise HTTPException(
                status_code=404,
                detail=f"Endpoint '{endpoint_name}' not found. Please deploy a model first."
            )
        
        if endpoint_status != "InService":
            raise HTTPException(
                status_code=503,
                detail=f"Endpoint '{endpoint_name}' is not ready. Status: {endpoint_status}"
            )
        
        # Prepare input data
        input_data = np.array([request.features])
        
        # Invoke SageMaker endpoint
        runtime_client = get_sagemaker_runtime_client()
        
        response = runtime_client.invoke_endpoint(
            EndpointName=endpoint_name,
            ContentType='application/json',
            Body=json.dumps(input_data.tolist())
        )
        
        # Parse response
        result = json.loads(response['Body'].read().decode())
        
        # Extract prediction (format depends on model output)
        if isinstance(result, list):
            prediction = int(result[0]) if len(result) > 0 else 0
            probability = None
        else:
            prediction = int(result)
            probability = None
        
        logger.info(f"Prediction: {prediction}")
        
        # Log prediction to S3 in background
        log_location = None
        background_tasks.add_task(
            prediction_logger.log_prediction_sync,
            request.features,
            prediction,
            probability,
            endpoint_name
        )
        
        return PredictResponse(
            prediction=prediction,
            probability=probability,
            endpoint_name=endpoint_name,
            log_location=log_location
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.get("/endpoint/status")
async def get_endpoint_status(endpoint_name: str = None):
    """
    Get the status of a SageMaker endpoint.
    
    Args:
        endpoint_name: Endpoint name (uses default if not provided)
    
    Returns:
        Endpoint status information
    """
    try:
        endpoint_name = endpoint_name or settings.sagemaker_endpoint_name
        status = check_endpoint_status(endpoint_name)
        
        if status is None:
            return JSONResponse(
                status_code=404,
                content={
                    "endpoint_name": endpoint_name,
                    "status": "NotFound",
                    "message": f"Endpoint '{endpoint_name}' does not exist"
                }
            )
        
        return {
            "endpoint_name": endpoint_name,
            "status": status,
            "message": f"Endpoint status: {status}"
        }
        
    except Exception as e:
        logger.error(f"Failed to get endpoint status: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to get endpoint status: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="InternalServerError",
            message="An unexpected error occurred",
            detail=str(exc)
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info"
    )
