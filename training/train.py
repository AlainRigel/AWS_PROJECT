"""
SageMaker training script for scikit-learn model.
This script is executed within SageMaker training jobs.
"""

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments for SageMaker."""
    parser = argparse.ArgumentParser()
    
    # Hyperparameters
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=10)
    parser.add_argument('--min-samples-split', type=int, default=2)
    parser.add_argument('--min-samples-leaf', type=int, default=1)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--test-size', type=float, default=0.2)
    
    # SageMaker specific arguments
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN', '/opt/ml/input/data/train'))
    parser.add_argument('--output-data-dir', type=str, default=os.environ.get('SM_OUTPUT_DATA_DIR', '/opt/ml/output'))
    
    return parser.parse_args()


def load_data(data_dir: str) -> pd.DataFrame:
    """
    Load training data from CSV file.
    
    Args:
        data_dir: Directory containing training data
    
    Returns:
        DataFrame with training data
    """
    logger.info(f"Loading data from {data_dir}")
    
    # Find CSV file in the directory
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not csv_files:
        raise ValueError(f"No CSV files found in {data_dir}")
    
    # Use the first CSV file found
    data_path = os.path.join(data_dir, csv_files[0])
    logger.info(f"Reading data from {data_path}")
    
    df = pd.read_csv(data_path)
    logger.info(f"Loaded data with shape: {df.shape}")
    
    return df


def prepare_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Prepare data for training by splitting features and target.
    
    Args:
        df: Input DataFrame
        test_size: Proportion of data for testing
        random_state: Random seed
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    logger.info("Preparing data for training...")
    
    # Separate features and target
    if 'target' not in df.columns:
        raise ValueError("DataFrame must contain a 'target' column")
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target shape: {y.shape}")
    logger.info(f"Target distribution:\n{y.value_counts()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    
    logger.info(f"Training set size: {len(X_train)}")
    logger.info(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, hyperparameters: dict) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.
    
    Args:
        X_train: Training features
        y_train: Training labels
        hyperparameters: Model hyperparameters
    
    Returns:
        Trained model
    """
    logger.info("Training Random Forest model...")
    logger.info(f"Hyperparameters: {hyperparameters}")
    
    model = RandomForestClassifier(
        n_estimators=hyperparameters['n_estimators'],
        max_depth=hyperparameters['max_depth'],
        min_samples_split=hyperparameters['min_samples_split'],
        min_samples_leaf=hyperparameters['min_samples_leaf'],
        random_state=hyperparameters['random_state'],
        n_jobs=-1,
        verbose=1
    )
    
    model.fit(X_train, y_train)
    logger.info("Model training completed")
    
    return model


def evaluate_model(model, X_test, y_test, output_dir: str):
    """
    Evaluate model performance and save metrics.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels
        output_dir: Directory to save evaluation results
    """
    logger.info("Evaluating model...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    
    # Classification report
    report = classification_report(y_test, y_pred)
    logger.info(f"Classification Report:\n{report}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    logger.info(f"Confusion Matrix:\n{cm}")
    
    # Save metrics
    metrics = {
        'accuracy': float(accuracy),
        'classification_report': report,
        'confusion_matrix': cm.tolist()
    }
    
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Metrics saved to {metrics_path}")
    
    # Feature importance
    if hasattr(model, 'feature_importances_'):
        feature_importance = model.feature_importances_
        logger.info(f"Top 5 important features: {np.argsort(feature_importance)[-5:]}")


def save_model(model, model_dir: str):
    """
    Save trained model to disk.
    
    Args:
        model: Trained model
        model_dir: Directory to save the model
    """
    logger.info(f"Saving model to {model_dir}")
    
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'model.joblib')
    
    joblib.dump(model, model_path)
    logger.info(f"Model saved successfully to {model_path}")


def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    logger.info("="*50)
    logger.info("Starting SageMaker Training Job")
    logger.info("="*50)
    
    # Load data
    df = load_data(args.train)
    
    # Prepare data
    X_train, X_test, y_train, y_test = prepare_data(
        df,
        test_size=args.test_size,
        random_state=args.random_state
    )
    
    # Hyperparameters
    hyperparameters = {
        'n_estimators': args.n_estimators,
        'max_depth': args.max_depth,
        'min_samples_split': args.min_samples_split,
        'min_samples_leaf': args.min_samples_leaf,
        'random_state': args.random_state
    }
    
    # Train model
    model = train_model(X_train, y_train, hyperparameters)
    
    # Evaluate model
    evaluate_model(model, X_test, y_test, args.output_data_dir)
    
    # Save model
    save_model(model, args.model_dir)
    
    logger.info("="*50)
    logger.info("Training Job Completed Successfully")
    logger.info("="*50)


if __name__ == "__main__":
    main()
