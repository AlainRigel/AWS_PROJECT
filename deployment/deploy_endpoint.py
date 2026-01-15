"""
Deploy trained model as SageMaker endpoint.
Creates and manages SageMaker endpoints for real-time inference.
"""

import sagemaker
from sagemaker.sklearn import SKLearnModel
from datetime import datetime
import logging
from typing import Optional

from config.settings import settings
from utils.aws_helpers import (
    get_sagemaker_session,
    get_sagemaker_execution_role,
    check_endpoint_status
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelDeployer:
    """Manages SageMaker model deployment."""
    
    def __init__(self):
        """Initialize the model deployer."""
        self.session = get_sagemaker_session()
        self.role = get_sagemaker_execution_role()
        logger.info("Model Deployer initialized")
    
    def deploy_model(
        self,
        model_data_s3_uri: str,
        endpoint_name: str = None,
        instance_type: str = None,
        instance_count: int = 1,
        wait: bool = True
    ) -> str:
        """
        Deploy a trained model as a SageMaker endpoint.
        
        Args:
            model_data_s3_uri: S3 URI of the model artifacts (model.tar.gz)
            endpoint_name: Name for the endpoint (auto-generated if not provided)
            instance_type: EC2 instance type for the endpoint
            instance_count: Number of instances
            wait: Whether to wait for endpoint to be in service
        
        Returns:
            Endpoint name
        """
        # Set defaults
        if endpoint_name is None:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            endpoint_name = f"{settings.sagemaker_endpoint_name}-{timestamp}"
        
        if instance_type is None:
            instance_type = settings.sagemaker_endpoint_instance_type
        
        logger.info("="*60)
        logger.info("Deploying Model to SageMaker Endpoint")
        logger.info("="*60)
        logger.info(f"Endpoint Name: {endpoint_name}")
        logger.info(f"Model Data: {model_data_s3_uri}")
        logger.info(f"Instance Type: {instance_type}")
        logger.info(f"Instance Count: {instance_count}")
        
        try:
            # Create SKLearn model
            sklearn_model = SKLearnModel(
                model_data=model_data_s3_uri,
                role=self.role,
                entry_point='train.py',  # Inference uses the same script
                source_dir='training',
                framework_version=settings.model_framework_version,
                py_version=settings.python_version,
                sagemaker_session=self.session
            )
            
            logger.info("Deploying endpoint...")
            logger.info("This may take several minutes...")
            
            # Deploy the model
            predictor = sklearn_model.deploy(
                initial_instance_count=instance_count,
                instance_type=instance_type,
                endpoint_name=endpoint_name,
                wait=wait
            )
            
            if wait:
                logger.info("Endpoint deployed successfully!")
                logger.info(f"Endpoint is in service: {endpoint_name}")
            else:
                logger.info("Endpoint deployment initiated!")
                logger.info("Deployment is in progress asynchronously.")
            
            logger.info("="*60)
            
            return endpoint_name
            
        except Exception as e:
            logger.error(f"Failed to deploy endpoint: {e}")
            raise
    
    def update_endpoint(
        self,
        endpoint_name: str,
        model_data_s3_uri: str,
        instance_type: str = None,
        instance_count: int = 1,
        wait: bool = True
    ) -> str:
        """
        Update an existing endpoint with a new model.
        
        Args:
            endpoint_name: Name of the existing endpoint
            model_data_s3_uri: S3 URI of the new model artifacts
            instance_type: EC2 instance type
            instance_count: Number of instances
            wait: Whether to wait for update to complete
        
        Returns:
            Endpoint name
        """
        if instance_type is None:
            instance_type = settings.sagemaker_endpoint_instance_type
        
        logger.info(f"Updating endpoint: {endpoint_name}")
        
        try:
            # Create new model
            sklearn_model = SKLearnModel(
                model_data=model_data_s3_uri,
                role=self.role,
                entry_point='train.py',
                source_dir='training',
                framework_version=settings.model_framework_version,
                py_version=settings.python_version,
                sagemaker_session=self.session
            )
            
            # Update endpoint
            predictor = sklearn_model.deploy(
                initial_instance_count=instance_count,
                instance_type=instance_type,
                endpoint_name=endpoint_name,
                update_endpoint=True,
                wait=wait
            )
            
            logger.info(f"Endpoint updated successfully: {endpoint_name}")
            return endpoint_name
            
        except Exception as e:
            logger.error(f"Failed to update endpoint: {e}")
            raise
    
    def delete_endpoint(self, endpoint_name: str):
        """
        Delete a SageMaker endpoint.
        
        Args:
            endpoint_name: Name of the endpoint to delete
        """
        logger.info(f"Deleting endpoint: {endpoint_name}")
        
        try:
            client = self.session.sagemaker_client
            client.delete_endpoint(EndpointName=endpoint_name)
            logger.info(f"Endpoint deleted successfully: {endpoint_name}")
        except Exception as e:
            logger.error(f"Failed to delete endpoint: {e}")
            raise
    
    def get_endpoint_status(self, endpoint_name: str) -> Optional[str]:
        """
        Get the status of an endpoint.
        
        Args:
            endpoint_name: Name of the endpoint
        
        Returns:
            Endpoint status or None if doesn't exist
        """
        return check_endpoint_status(endpoint_name)


def deploy_from_training_job(
    training_job_name: str,
    endpoint_name: str = None,
    wait: bool = True
) -> str:
    """
    Deploy a model from a completed training job.
    
    Args:
        training_job_name: Name of the completed training job
        endpoint_name: Name for the endpoint
        wait: Whether to wait for deployment
    
    Returns:
        Endpoint name
    """
    deployer = ModelDeployer()
    
    # Get model artifacts from training job
    try:
        client = deployer.session.sagemaker_client
        response = client.describe_training_job(TrainingJobName=training_job_name)
        model_data = response['ModelArtifacts']['S3ModelArtifacts']
        
        logger.info(f"Retrieved model artifacts from training job: {training_job_name}")
        logger.info(f"Model location: {model_data}")
        
        # Deploy the model
        endpoint_name = deployer.deploy_model(
            model_data_s3_uri=model_data,
            endpoint_name=endpoint_name,
            wait=wait
        )
        
        return endpoint_name
        
    except Exception as e:
        logger.error(f"Failed to deploy from training job: {e}")
        raise


if __name__ == "__main__":
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Deploy SageMaker endpoint")
    parser.add_argument("--training-job", type=str, help="Training job name")
    parser.add_argument("--model-data", type=str, help="S3 URI of model artifacts")
    parser.add_argument("--endpoint-name", type=str, help="Endpoint name")
    parser.add_argument("--no-wait", action="store_true", help="Don't wait for deployment")
    
    args = parser.parse_args()
    
    if args.training_job:
        endpoint_name = deploy_from_training_job(
            args.training_job,
            endpoint_name=args.endpoint_name,
            wait=not args.no_wait
        )
    elif args.model_data:
        deployer = ModelDeployer()
        endpoint_name = deployer.deploy_model(
            model_data_s3_uri=args.model_data,
            endpoint_name=args.endpoint_name,
            wait=not args.no_wait
        )
    else:
        parser.error("Either --training-job or --model-data must be provided")
    
    print(f"\nEndpoint deployed: {endpoint_name}")
