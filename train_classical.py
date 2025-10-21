import logging
import os
import sys
import argparse
from typing import Dict, Any
import numpy as np
import pandas as pd
import yaml

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import EmotionDataLoader
from preprocessing import TextPreprocessor
from classical_models import ClassicalModels

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_classical_models(config_path: str = "config.yaml", 
                          save_processed_data: bool = True) -> Dict[str, Any]:
    """
    Train all classical machine learning models.
    
    Args:
        config_path: Path to the configuration file
        save_processed_data: Whether to save processed data
        
    Returns:
        Dictionary containing training results
    """
    logger.info("Starting classical models training...")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seed for reproducibility
    np.random.seed(config['random_seed'])
    
    # Load data
    logger.info("Loading dataset...")
    loader = EmotionDataLoader(config_path)
    data_dict = loader.load_dataset()
    
    # Print dataset information
    loader.print_data_info(data_dict)
    
    # Preprocess data
    logger.info("Preprocessing data...")
    preprocessor = TextPreprocessor(config_path)
    processed_data = preprocessor.preprocess_data(data_dict)
    
    # Save processed data if requested
    if save_processed_data:
        loader.save_processed_data(processed_data)
    
    # Initialize classical models
    logger.info("Initializing classical models...")
    classical_models = ClassicalModels(config_path)
    classical_models.initialize_models()
    
    # Prepare training data
    X_train = processed_data['train']['tfidf_features']
    y_train = processed_data['train']['labels']
    
    # Prepare validation data if available
    X_val = None
    y_val = None
    if 'validation' in processed_data:
        X_val = processed_data['validation']['tfidf_features']
        y_val = processed_data['validation']['labels']
    
    # Train all models
    logger.info("Training all classical models...")
    training_results = classical_models.train_all_models(X_train, y_train, X_val, y_val)
    
    # Print training results
    print("\n" + "="*60)
    print("CLASSICAL MODELS TRAINING RESULTS")
    print("="*60)
    
    for model_name, result in training_results.items():
        if 'error' not in result:
            print(f"\n{model_name.upper().replace('_', ' ')}:")
            print(f"  Best CV Score (F1-macro): {result['best_score']:.4f}")
            if result.get('val_score'):
                print(f"  Validation Score (F1-macro): {result['val_score']:.4f}")
            print(f"  Best Parameters: {result['best_params']}")
        else:
            print(f"\n{model_name.upper().replace('_', ' ')}: ERROR - {result['error']}")
    
    # Print model summary
    print("\n" + "-"*60)
    print("MODEL SUMMARY")
    print("-"*60)
    summary_df = classical_models.get_model_summary()
    print(summary_df.to_string(index=False))
    
    # Save models
    logger.info("Saving trained models...")
    classical_models.save_models()
    
    # Determine best model
    best_model_name = classical_models.best_model_name
    best_score = classical_models.best_score
    
    print(f"\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    print(f"Best Model: {best_model_name.replace('_', ' ').title()}")
    print(f"Best Score: {best_score:.4f}")
    print(f"Models saved to: {config['paths']['models_dir']}")
    
    return {
        'training_results': training_results,
        'best_model_name': best_model_name,
        'best_score': best_score,
        'model_summary': summary_df
    }


def main():
    """Main function for training classical models."""
    parser = argparse.ArgumentParser(description='Train classical ML models for emotion classification')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--no-save-data', action='store_true',
                       help='Do not save processed data')
    
    args = parser.parse_args()
    
    try:
        # Train models
        results = train_classical_models(
            config_path=args.config,
            save_processed_data=not args.no_save_data
        )
        
        logger.info("Classical models training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
