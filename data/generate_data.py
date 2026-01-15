"""
Generate synthetic dataset for ML training.
Creates a classification dataset and saves it as CSV.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
from pathlib import Path
import argparse
from datetime import datetime

from config.settings import settings


def generate_classification_dataset(
    n_samples: int = 1000,
    n_features: int = 20,
    n_informative: int = 15,
    n_classes: int = 2,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Generate a synthetic classification dataset.
    
    Args:
        n_samples: Number of samples to generate
        n_features: Total number of features
        n_informative: Number of informative features
        n_classes: Number of classes for classification
        random_state: Random seed for reproducibility
    
    Returns:
        DataFrame with features and target column
    """
    print(f"Generating dataset with {n_samples} samples and {n_features} features...")
    
    # Generate classification dataset
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_features - n_informative,
        n_classes=n_classes,
        random_state=random_state,
        flip_y=0.1  # Add some noise
    )
    
    # Create feature names
    feature_names = [f"feature_{i}" for i in range(n_features)]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    print(f"Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print(f"Target distribution:\n{df['target'].value_counts()}")
    
    return df


def save_dataset(df: pd.DataFrame, filename: str = None) -> Path:
    """
    Save dataset to CSV file.
    
    Args:
        df: DataFrame to save
        filename: Optional custom filename
    
    Returns:
        Path to saved file
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"training_data_{timestamp}.csv"
    
    # Ensure .csv extension
    if not filename.endswith('.csv'):
        filename += '.csv'
    
    filepath = settings.data_dir / filename
    df.to_csv(filepath, index=False)
    
    print(f"Dataset saved to: {filepath}")
    print(f"File size: {filepath.stat().st_size / 1024:.2f} KB")
    
    return filepath


def main():
    """Main function to generate and save dataset."""
    parser = argparse.ArgumentParser(description="Generate synthetic dataset for ML training")
    parser.add_argument("--samples", type=int, default=1000, help="Number of samples")
    parser.add_argument("--features", type=int, default=20, help="Number of features")
    parser.add_argument("--classes", type=int, default=2, help="Number of classes")
    parser.add_argument("--output", type=str, default="training_data.csv", help="Output filename")
    
    args = parser.parse_args()
    
    # Generate dataset
    df = generate_classification_dataset(
        n_samples=args.samples,
        n_features=args.features,
        n_classes=args.classes
    )
    
    # Save dataset
    filepath = save_dataset(df, args.output)
    
    print("\n" + "="*50)
    print("Dataset generation complete!")
    print(f"File: {filepath}")
    print(f"Ready to upload to S3: {settings.get_s3_data_path(args.output)}")
    print("="*50)


if __name__ == "__main__":
    main()
