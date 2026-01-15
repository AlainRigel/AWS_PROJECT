"""
S3 Manager for uploading and downloading files.
Handles all S3 operations with proper error handling.
"""

import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from pathlib import Path
from typing import Optional
import logging

from config.settings import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class S3Manager:
    """Manages S3 operations for the ML pipeline."""
    
    def __init__(self):
        """Initialize S3 client using IAM role credentials."""
        try:
            self.s3_client = boto3.client('s3', region_name=settings.aws_region)
            self.bucket_name = settings.s3_bucket_name
            logger.info(f"S3 Manager initialized for bucket: {self.bucket_name}")
        except NoCredentialsError:
            logger.error("No AWS credentials found. Ensure EC2 instance has proper IAM role.")
            raise
    
    def upload_file(
        self,
        local_path: Path,
        s3_key: str,
        metadata: Optional[dict] = None
    ) -> bool:
        """
        Upload a file to S3.
        
        Args:
            local_path: Path to local file
            s3_key: S3 object key (path within bucket)
            metadata: Optional metadata to attach to the object
        
        Returns:
            True if successful, False otherwise
        """
        try:
            local_path = Path(local_path)
            if not local_path.exists():
                logger.error(f"File not found: {local_path}")
                return False
            
            extra_args = {}
            if metadata:
                extra_args['Metadata'] = metadata
            
            logger.info(f"Uploading {local_path} to s3://{self.bucket_name}/{s3_key}")
            
            self.s3_client.upload_file(
                str(local_path),
                self.bucket_name,
                s3_key,
                ExtraArgs=extra_args
            )
            
            logger.info(f"Upload successful: s3://{self.bucket_name}/{s3_key}")
            return True
            
        except ClientError as e:
            logger.error(f"Failed to upload file: {e}")
            return False
    
    def download_file(
        self,
        s3_key: str,
        local_path: Path
    ) -> bool:
        """
        Download a file from S3.
        
        Args:
            s3_key: S3 object key
            local_path: Local path to save the file
        
        Returns:
            True if successful, False otherwise
        """
        try:
            local_path = Path(local_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Downloading s3://{self.bucket_name}/{s3_key} to {local_path}")
            
            self.s3_client.download_file(
                self.bucket_name,
                s3_key,
                str(local_path)
            )
            
            logger.info(f"Download successful: {local_path}")
            return True
            
        except ClientError as e:
            logger.error(f"Failed to download file: {e}")
            return False
    
    def upload_data_file(self, local_path: Path, filename: str = None) -> Optional[str]:
        """
        Upload a data file to the data prefix in S3.
        
        Args:
            local_path: Path to local file
            filename: Optional custom filename (uses local filename if not provided)
        
        Returns:
            S3 URI if successful, None otherwise
        """
        if filename is None:
            filename = Path(local_path).name
        
        s3_key = f"{settings.s3_data_prefix}/{filename}"
        
        if self.upload_file(local_path, s3_key):
            return f"s3://{self.bucket_name}/{s3_key}"
        return None
    
    def upload_log_file(self, local_path: Path, log_filename: str) -> Optional[str]:
        """
        Upload a log file to the logs prefix in S3.
        
        Args:
            local_path: Path to local log file
            log_filename: Name for the log file in S3
        
        Returns:
            S3 URI if successful, None otherwise
        """
        s3_key = f"{settings.s3_logs_prefix}/{log_filename}"
        
        if self.upload_file(local_path, s3_key):
            return f"s3://{self.bucket_name}/{s3_key}"
        return None
    
    def list_objects(self, prefix: str) -> list:
        """
        List objects in S3 with given prefix.
        
        Args:
            prefix: S3 prefix to filter objects
        
        Returns:
            List of object keys
        """
        try:
            response = self.s3_client.list_objects_v2(
                Bucket=self.bucket_name,
                Prefix=prefix
            )
            
            if 'Contents' in response:
                return [obj['Key'] for obj in response['Contents']]
            return []
            
        except ClientError as e:
            logger.error(f"Failed to list objects: {e}")
            return []
    
    def check_bucket_exists(self) -> bool:
        """
        Check if the configured S3 bucket exists and is accessible.
        
        Returns:
            True if bucket exists and is accessible, False otherwise
        """
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Bucket {self.bucket_name} is accessible")
            return True
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code == '404':
                logger.error(f"Bucket {self.bucket_name} does not exist")
            elif error_code == '403':
                logger.error(f"Access denied to bucket {self.bucket_name}")
            else:
                logger.error(f"Error accessing bucket: {e}")
            return False


# Global S3 manager instance
s3_manager = S3Manager()
