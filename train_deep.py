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
from deep_models import DeepLearningModels

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_deep_models(config_path: str = "config.yaml", 
                     model_types: list = None,
                     save_processed_data: bool = True) -> Dict[str, Any]:
    """
    Train deep learning models (BERT and/or LSTM).
    
    Args:
        config_path: Path to the configuration file
        model_types: List of model types to train ['bert', 'lstm'] (if None, trains both)
        save_processed_data: Whether to save processed data
        
    Returns:
        Dictionary containing training results
    """
    logger.info("Starting deep learning models training...")
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set random seed for reproducibility
    np.random.seed(config['random_seed'])
    
    # Default to training both models if none specified
    if model_types is None:
        model_types = ['bert', 'lstm']
    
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
    
    # Initialize deep learning models
    logger.info("Initializing deep learning models...")
    deep_models = DeepLearningModels(config_path)
    
    # Create data loaders
    data_loaders = deep_models.create_data_loaders(processed_data)
    
    # Get number of classes
    num_classes = len(set(processed_data['train']['labels']))
    logger.info(f"Number of emotion classes: {num_classes}")
    
    training_results = {}
    
    # Train BERT model
    if 'bert' in model_types:
        logger.info("Training BERT model...")
        try:
            bert_results = deep_models.train_bert_model(
                data_loaders['train'],
                data_loaders['validation'],
                num_classes
            )
            training_results['bert'] = bert_results
            
            print(f"\nBERT Training Results:")
            print(f"  Best Validation F1: {bert_results['best_val_f1']:.4f}")
            
        except Exception as e:
            logger.error(f"Error training BERT model: {e}")
            training_results['bert'] = {'error': str(e)}
    
    # Train LSTM model
    if 'lstm' in model_types:
        logger.info("Training LSTM model...")
        try:
            # For LSTM, we need to determine vocab size
            # This is a simplified approach - in practice, you'd want to build a proper vocabulary
            vocab_size = 30000  # Common vocabulary size for LSTM
            
            lstm_results = deep_models.train_lstm_model(
                data_loaders['train'],
                data_loaders['validation'],
                vocab_size,
                num_classes
            )
            training_results['lstm'] = lstm_results
            
            print(f"\nLSTM Training Results:")
            print(f"  Best Validation F1: {lstm_results['best_val_f1']:.4f}")
            
        except Exception as e:
            logger.error(f"Error training LSTM model: {e}")
            training_results['lstm'] = {'error': str(e)}
    
    # Print training summary
    print("\n" + "="*60)
    print("DEEP LEARNING MODELS TRAINING RESULTS")
    print("="*60)
    
    best_model_name = None
    best_score = 0
    
    for model_name, result in training_results.items():
        if 'error' not in result:
            print(f"\n{model_name.upper()} Model:")
            print(f"  Best Validation F1: {result['best_val_f1']:.4f}")
            
            # Update best model
            if result['best_val_f1'] > best_score:
                best_score = result['best_val_f1']
                best_model_name = model_name
        else:
            print(f"\n{model_name.upper()} Model: ERROR - {result['error']}")
    
    # Save models
    logger.info("Saving trained models...")
    deep_models.save_models()
    
    # Plot training histories
    logger.info("Generating training history plots...")
    reports_dir = config['paths']['reports_dir']
    os.makedirs(reports_dir, exist_ok=True)
    
    for model_name in model_types:
        if model_name in training_results and 'error' not in training_results[model_name]:
            plot_path = os.path.join(reports_dir, f'{model_name}_training_history.png')
            try:
                deep_models.plot_training_history(model_name, plot_path)
            except Exception as e:
                logger.warning(f"Could not generate plot for {model_name}: {e}")
    
    print(f"\n" + "="*60)
    print("TRAINING COMPLETED")
    print("="*60)
    if best_model_name:
        print(f"Best Model: {best_model_name.upper()}")
        print(f"Best Score: {best_score:.4f}")
    print(f"Models saved to: {config['paths']['models_dir']}")
    print(f"Training plots saved to: {reports_dir}")
    
    return {
        'training_results': training_results,
        'best_model_name': best_model_name,
        'best_score': best_score
    }


def main():
    """Main function for training deep learning models."""
    parser = argparse.ArgumentParser(description='Train deep learning models for emotion classification')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--models', nargs='+', choices=['bert', 'lstm'],
                       help='Models to train (default: both)')
    parser.add_argument('--no-save-data', action='store_true',
                       help='Do not save processed data')
    
    args = parser.parse_args()
    
    try:
        # Train models
        results = train_deep_models(
            config_path=args.config,
            model_types=args.models,
            save_processed_data=not args.no_save_data
        )
        
        logger.info("Deep learning models training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
