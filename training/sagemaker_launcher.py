"""
SageMaker training job launcher.
Launches training jobs on SageMaker from EC2.
"""

import sagemaker
from sagemaker.sklearn import SKLearn
from datetime import datetime
import logging
from typing import Optional, Dict

from config.settings import settings
from utils.aws_helpers import (
    get_sagemaker_session,
    get_sagemaker_execution_role,
    check_training_job_status
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SageMakerTrainingLauncher:
    """Manages SageMaker training job launches."""
    
    def __init__(self):
        """Initialize the training launcher."""
        self.session = get_sagemaker_session()
        self.role = get_sagemaker_execution_role()
        logger.info("SageMaker Training Launcher initialized")
    
    def launch_training_job(
        self,
        data_s3_uri: str,
        hyperparameters: Optional[Dict] = None,
        instance_type: str = None,
        instance_count: int = 1,
        max_run_seconds: int = None,
        wait: bool = False
    ) -> str:
        """
        Launch a SageMaker training job.
        
        Args:
            data_s3_uri: S3 URI of the training data
            hyperparameters: Model hyperparameters
            instance_type: EC2 instance type for training
            instance_count: Number of instances
            max_run_seconds: Maximum training time in seconds
            wait: Whether to wait for job completion
        
        Returns:
            Training job name
        """
        # Set defaults
        if instance_type is None:
            instance_type = settings.sagemaker_training_instance_type
        
        if max_run_seconds is None:
            max_run_seconds = settings.max_training_time_seconds
        
        if hyperparameters is None:
            hyperparameters = {
                'n-estimators': 100,
                'max-depth': 10,
                'min-samples-split': 2,
                'min-samples-leaf': 1,
                'random-state': 42,
                'test-size': 0.2
            }
        
        # Generate unique job name
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        job_name = f"{settings.training_job_prefix}-{timestamp}"
        
        logger.info("="*60)
        logger.info("Launching SageMaker Training Job")
        logger.info("="*60)
        logger.info(f"Job Name: {job_name}")
        logger.info(f"Instance Type: {instance_type}")
        logger.info(f"Instance Count: {instance_count}")
        logger.info(f"Data Location: {data_s3_uri}")
        logger.info(f"Hyperparameters: {hyperparameters}")
        logger.info(f"Max Runtime: {max_run_seconds}s ({max_run_seconds/3600:.1f}h)")
        
        try:
            # Create SKLearn estimator
            sklearn_estimator = SKLearn(
                entry_point='train.py',
                source_dir='training',
                role=self.role,
                instance_type=instance_type,
                instance_count=instance_count,
                framework_version=settings.model_framework_version,
                py_version=settings.python_version,
                hyperparameters=hyperparameters,
                max_run=max_run_seconds,
                sagemaker_session=self.session,
                base_job_name=settings.training_job_prefix,
                output_path=f"s3://{settings.s3_bucket_name}/{settings.s3_model_prefix}",
                code_location=f"s3://{settings.s3_bucket_name}/code"
            )
            
            # Start training
            logger.info("Starting training job...")
            sklearn_estimator.fit(
                {'train': data_s3_uri},
                job_name=job_name,
                wait=wait,
                logs='All' if wait else None
            )
            
            if wait:
                logger.info("Training job completed successfully!")
                logger.info(f"Model artifacts: {sklearn_estimator.model_data}")
            else:
                logger.info("Training job launched successfully!")
                logger.info("Job is running asynchronously.")
                logger.info(f"Check status with: aws sagemaker describe-training-job --training-job-name {job_name}")
            
            logger.info("="*60)
            
            return job_name
            
        except Exception as e:
            logger.error(f"Failed to launch training job: {e}")
            raise
    
    def get_job_status(self, job_name: str) -> Optional[str]:
        """
        Get the status of a training job.
        
        Args:
            job_name: Name of the training job
        
        Returns:
            Job status string or None if job doesn't exist
        """
        return check_training_job_status(job_name)
    
    def get_model_artifacts(self, job_name: str) -> Optional[str]:
        """
        Get the S3 URI of model artifacts from a completed training job.
        
        Args:
            job_name: Name of the training job
        
        Returns:
            S3 URI of model artifacts or None if not available
        """
        try:
            client = self.session.sagemaker_client
            response = client.describe_training_job(TrainingJobName=job_name)
            
            status = response['TrainingJobStatus']
            
            if status == 'Completed':
                model_artifacts = response['ModelArtifacts']['S3ModelArtifacts']
                logger.info(f"Model artifacts location: {model_artifacts}")
                return model_artifacts
            else:
                logger.warning(f"Training job status is '{status}', not 'Completed'")
                return None
                
        except Exception as e:
            logger.error(f"Failed to get model artifacts: {e}")
            return None


def launch_training(
    data_filename: str,
    hyperparameters: Optional[Dict] = None,
    wait: bool = False
) -> str:
    """
    Convenience function to launch a training job.
    
    Args:
        data_filename: Name of the data file in S3
        hyperparameters: Model hyperparameters
        wait: Whether to wait for completion
    
    Returns:
        Training job name
    """
    # Construct S3 URI
    data_s3_uri = settings.get_s3_data_path(data_filename)
    
    # Create launcher and start job
    launcher = SageMakerTrainingLauncher()
    job_name = launcher.launch_training_job(
        data_s3_uri=data_s3_uri,
        hyperparameters=hyperparameters,
        wait=wait
    )
    
    return job_name


if __name__ == "__main__":
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Launch SageMaker training job")
    parser.add_argument("--data-file", type=str, required=True, help="Data filename in S3")
    parser.add_argument("--wait", action="store_true", help="Wait for job completion")
    
    args = parser.parse_args()
    
    job_name = launch_training(args.data_file, wait=args.wait)
    print(f"\nTraining job launched: {job_name}")
