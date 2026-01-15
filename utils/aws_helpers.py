"""
AWS helper utilities for boto3 and SageMaker SDK.
Provides centralized AWS client and session management.
"""

import boto3
import sagemaker
from sagemaker import get_execution_role
from botocore.exceptions import ClientError
import logging
from typing import Optional

from config.settings import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_boto3_client(service_name: str, region_name: str = None):
    """
    Create a boto3 client for the specified AWS service.
    
    Args:
        service_name: AWS service name (e.g., 's3', 'sagemaker')
        region_name: AWS region (uses settings default if not provided)
    
    Returns:
        Boto3 client instance
    """
    if region_name is None:
        region_name = settings.aws_region
    
    try:
        client = boto3.client(service_name, region_name=region_name)
        logger.info(f"Created {service_name} client for region {region_name}")
        return client
    except Exception as e:
        logger.error(f"Failed to create {service_name} client: {e}")
        raise


def get_boto3_session(region_name: str = None) -> boto3.Session:
    """
    Create a boto3 session.
    
    Args:
        region_name: AWS region (uses settings default if not provided)
    
    Returns:
        Boto3 session instance
    """
    if region_name is None:
        region_name = settings.aws_region
    
    session = boto3.Session(region_name=region_name)
    logger.info(f"Created boto3 session for region {region_name}")
    return session


def get_sagemaker_session() -> sagemaker.Session:
    """
    Create a SageMaker session.
    
    Returns:
        SageMaker session instance
    """
    try:
        boto_session = get_boto3_session()
        sagemaker_session = sagemaker.Session(boto_session=boto_session)
        logger.info("Created SageMaker session")
        return sagemaker_session
    except Exception as e:
        logger.error(f"Failed to create SageMaker session: {e}")
        raise


def get_sagemaker_execution_role() -> str:
    """
    Get the SageMaker execution role ARN.
    
    First tries to get from environment variable (SAGEMAKER_ROLE_ARN).
    If running on SageMaker notebook, uses get_execution_role().
    
    Returns:
        IAM role ARN string
    
    Raises:
        ValueError: If role ARN is not configured
    """
    # Try to get from settings (environment variable)
    if settings.sagemaker_role_arn:
        logger.info(f"Using SageMaker role from environment: {settings.sagemaker_role_arn}")
        return settings.sagemaker_role_arn
    
    # Try to get from SageMaker execution environment
    try:
        role = get_execution_role()
        logger.info(f"Using SageMaker execution role: {role}")
        return role
    except Exception:
        logger.error(
            "Could not determine SageMaker execution role. "
            "Please set SAGEMAKER_ROLE_ARN in your .env file."
        )
        raise ValueError(
            "SAGEMAKER_ROLE_ARN not configured. "
            "Please set it in your .env file with the ARN of your SageMaker execution role."
        )


def verify_aws_credentials() -> bool:
    """
    Verify that AWS credentials are properly configured.
    
    Returns:
        True if credentials are valid, False otherwise
    """
    try:
        sts_client = get_boto3_client('sts')
        identity = sts_client.get_caller_identity()
        
        logger.info("AWS credentials verified successfully")
        logger.info(f"Account: {identity['Account']}")
        logger.info(f"ARN: {identity['Arn']}")
        
        return True
    except ClientError as e:
        logger.error(f"AWS credentials verification failed: {e}")
        return False
    except Exception as e:
        logger.error(f"Unexpected error verifying credentials: {e}")
        return False


def verify_s3_bucket_access(bucket_name: str = None) -> bool:
    """
    Verify access to the configured S3 bucket.
    
    Args:
        bucket_name: S3 bucket name (uses settings default if not provided)
    
    Returns:
        True if bucket is accessible, False otherwise
    """
    if bucket_name is None:
        bucket_name = settings.s3_bucket_name
    
    try:
        s3_client = get_boto3_client('s3')
        s3_client.head_bucket(Bucket=bucket_name)
        logger.info(f"S3 bucket '{bucket_name}' is accessible")
        return True
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == '404':
            logger.error(f"S3 bucket '{bucket_name}' does not exist")
        elif error_code == '403':
            logger.error(f"Access denied to S3 bucket '{bucket_name}'")
        else:
            logger.error(f"Error accessing S3 bucket: {e}")
        return False


def get_sagemaker_client():
    """
    Get a SageMaker boto3 client.
    
    Returns:
        SageMaker client instance
    """
    return get_boto3_client('sagemaker')


def get_sagemaker_runtime_client():
    """
    Get a SageMaker Runtime boto3 client for invoking endpoints.
    
    Returns:
        SageMaker Runtime client instance
    """
    return get_boto3_client('sagemaker-runtime')


def check_endpoint_status(endpoint_name: str) -> Optional[str]:
    """
    Check the status of a SageMaker endpoint.
    
    Args:
        endpoint_name: Name of the endpoint
    
    Returns:
        Endpoint status string or None if endpoint doesn't exist
    """
    try:
        client = get_sagemaker_client()
        response = client.describe_endpoint(EndpointName=endpoint_name)
        status = response['EndpointStatus']
        logger.info(f"Endpoint '{endpoint_name}' status: {status}")
        return status
    except ClientError as e:
        if e.response['Error']['Code'] == 'ValidationException':
            logger.warning(f"Endpoint '{endpoint_name}' does not exist")
            return None
        logger.error(f"Error checking endpoint status: {e}")
        return None


def check_training_job_status(job_name: str) -> Optional[str]:
    """
    Check the status of a SageMaker training job.
    
    Args:
        job_name: Name of the training job
    
    Returns:
        Training job status string or None if job doesn't exist
    """
    try:
        client = get_sagemaker_client()
        response = client.describe_training_job(TrainingJobName=job_name)
        status = response['TrainingJobStatus']
        logger.info(f"Training job '{job_name}' status: {status}")
        return status
    except ClientError as e:
        if e.response['Error']['Code'] == 'ValidationException':
            logger.warning(f"Training job '{job_name}' does not exist")
            return None
        logger.error(f"Error checking training job status: {e}")
        return None
