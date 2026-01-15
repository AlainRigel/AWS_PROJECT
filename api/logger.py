"""
Prediction logger for storing prediction logs in S3.
"""

import json
from datetime import datetime
from pathlib import Path
import logging
from typing import List, Optional
import asyncio

from config.settings import settings
from data.s3_manager import s3_manager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PredictionLogger:
    """Logs predictions to S3 for auditing and monitoring."""
    
    def __init__(self):
        """Initialize the prediction logger."""
        self.local_logs_dir = settings.logs_dir
        self.local_logs_dir.mkdir(exist_ok=True)
    
    async def log_prediction(
        self,
        features: List[float],
        prediction: int,
        probability: Optional[List[float]],
        endpoint_name: str
    ) -> Optional[str]:
        """
        Log a prediction to S3.
        
        Args:
            features: Input features
            prediction: Predicted class
            probability: Class probabilities
            endpoint_name: Endpoint used for prediction
        
        Returns:
            S3 URI of the log file or None if failed
        """
        try:
            # Create log entry
            timestamp = datetime.now()
            log_entry = {
                'timestamp': timestamp.isoformat(),
                'endpoint_name': endpoint_name,
                'features': features,
                'prediction': int(prediction),
                'probability': probability if probability else None,
                'feature_count': len(features)
            }
            
            # Generate log filename with timestamp
            log_filename = f"prediction_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
            local_log_path = self.local_logs_dir / log_filename
            
            # Save locally first
            with open(local_log_path, 'w') as f:
                json.dump(log_entry, f, indent=2)
            
            logger.info(f"Prediction logged locally: {local_log_path}")
            
            # Upload to S3 asynchronously
            s3_uri = await self._upload_to_s3_async(local_log_path, log_filename)
            
            # Clean up local file
            try:
                local_log_path.unlink()
            except Exception as e:
                logger.warning(f"Failed to delete local log file: {e}")
            
            return s3_uri
            
        except Exception as e:
            logger.error(f"Failed to log prediction: {e}")
            return None
    
    async def _upload_to_s3_async(self, local_path: Path, filename: str) -> Optional[str]:
        """
        Upload log file to S3 asynchronously.
        
        Args:
            local_path: Local file path
            filename: Filename for S3
        
        Returns:
            S3 URI or None if failed
        """
        try:
            # Run S3 upload in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            s3_uri = await loop.run_in_executor(
                None,
                s3_manager.upload_log_file,
                local_path,
                filename
            )
            
            if s3_uri:
                logger.info(f"Prediction log uploaded to S3: {s3_uri}")
            else:
                logger.warning("Failed to upload prediction log to S3")
            
            return s3_uri
            
        except Exception as e:
            logger.error(f"Error uploading log to S3: {e}")
            return None
    
    def log_prediction_sync(
        self,
        features: List[float],
        prediction: int,
        probability: Optional[List[float]],
        endpoint_name: str
    ) -> Optional[str]:
        """
        Synchronous version of log_prediction.
        
        Args:
            features: Input features
            prediction: Predicted class
            probability: Class probabilities
            endpoint_name: Endpoint used for prediction
        
        Returns:
            S3 URI of the log file or None if failed
        """
        try:
            # Create log entry
            timestamp = datetime.now()
            log_entry = {
                'timestamp': timestamp.isoformat(),
                'endpoint_name': endpoint_name,
                'features': features,
                'prediction': int(prediction),
                'probability': probability if probability else None,
                'feature_count': len(features)
            }
            
            # Generate log filename
            log_filename = f"prediction_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.json"
            local_log_path = self.local_logs_dir / log_filename
            
            # Save locally
            with open(local_log_path, 'w') as f:
                json.dump(log_entry, f, indent=2)
            
            logger.info(f"Prediction logged locally: {local_log_path}")
            
            # Upload to S3
            s3_uri = s3_manager.upload_log_file(local_log_path, log_filename)
            
            # Clean up local file
            try:
                local_log_path.unlink()
            except Exception:
                pass
            
            return s3_uri
            
        except Exception as e:
            logger.error(f"Failed to log prediction: {e}")
            return None


# Global logger instance
prediction_logger = PredictionLogger()
