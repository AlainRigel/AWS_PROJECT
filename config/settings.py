"""
Configuration settings for AWS ML Pipeline.
Loads environment variables and provides centralized configuration.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # AWS Configuration
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")
    aws_account_id: Optional[str] = os.getenv("AWS_ACCOUNT_ID")
    
    # S3 Configuration
    s3_bucket_name: str = os.getenv("S3_BUCKET_NAME", "ml-pipeline-bucket")
    s3_data_prefix: str = "data"
    s3_model_prefix: str = "models"
    s3_logs_prefix: str = "logs/predictions"
    
    # SageMaker Configuration
    sagemaker_role_arn: Optional[str] = os.getenv("SAGEMAKER_ROLE_ARN")
    sagemaker_training_instance_type: str = os.getenv(
        "SAGEMAKER_TRAINING_INSTANCE_TYPE", "ml.m5.large"
    )
    sagemaker_endpoint_instance_type: str = os.getenv(
        "SAGEMAKER_ENDPOINT_INSTANCE_TYPE", "ml.t2.medium"
    )
    sagemaker_endpoint_name: str = os.getenv(
        "SAGEMAKER_ENDPOINT_NAME", "ml-pipeline-endpoint"
    )
    
    # Model Configuration
    model_framework: str = "scikit-learn"
    model_framework_version: str = "1.2-1"
    python_version: str = "py3"
    
    # Training Configuration
    training_job_prefix: str = "ml-pipeline-training"
    max_training_time_seconds: int = 3600  # 1 hour
    
    # API Configuration
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    api_title: str = "AWS ML Pipeline API"
    api_version: str = "1.0.0"
    
    # Local Paths
    project_root: Path = Path(__file__).parent.parent
    data_dir: Path = project_root / "data"
    models_dir: Path = project_root / "models"
    logs_dir: Path = project_root / "logs"
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create local directories if they don't exist
        self.data_dir.mkdir(exist_ok=True)
        self.models_dir.mkdir(exist_ok=True)
        self.logs_dir.mkdir(exist_ok=True)
    
    def get_s3_data_path(self, filename: str) -> str:
        """Get full S3 path for data file."""
        return f"s3://{self.s3_bucket_name}/{self.s3_data_prefix}/{filename}"
    
    def get_s3_model_path(self, model_name: str) -> str:
        """Get full S3 path for model."""
        return f"s3://{self.s3_bucket_name}/{self.s3_model_prefix}/{model_name}"
    
    def get_s3_logs_path(self, log_file: str) -> str:
        """Get full S3 path for logs."""
        return f"s3://{self.s3_bucket_name}/{self.s3_logs_prefix}/{log_file}"
    
    def validate_aws_config(self) -> bool:
        """Validate that required AWS configuration is present."""
        if not self.sagemaker_role_arn:
            raise ValueError(
                "SAGEMAKER_ROLE_ARN environment variable is required. "
                "Please set it in your .env file."
            )
        return True


# Global settings instance
settings = Settings()
