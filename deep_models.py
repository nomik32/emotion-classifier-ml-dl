import logging
import os
import sys
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import yaml

# Import individual model classes
from bert_model import BERTModel
from lstm_model import LSTMModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DeepLearningModels:
    """
    Orchestrates deep learning models for emotion classification.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the deep learning models orchestrator.
        
        Args:
            config_path: Path to the configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize individual model instances
        self.models = {
            'bert': BERTModel(config_path),
            'lstm': LSTMModel(config_path)
        }
        
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        self.training_history = {}
        
        # Create models directory
        os.makedirs(self.config['paths']['models_dir'], exist_ok=True)
    
    def initialize_bert_model(self, num_classes: int):
        """
        Initialize BERT model.
        
        Args:
            num_classes: Number of emotion classes
            
        Returns:
            Initialized BERT model
        """
        return self.models['bert'].initialize_model(num_classes)
    
    def initialize_lstm_model(self, vocab_size: int, num_classes: int):
        """
        Initialize LSTM model.
        
        Args:
            vocab_size: Size of vocabulary
            num_classes: Number of emotion classes
            
        Returns:
            Initialized LSTM model
        """
        return self.models['lstm'].initialize_model(vocab_size, num_classes)
    
    def create_data_loaders(self, processed_data: Dict[str, Any], batch_size: int = None) -> Dict[str, DataLoader]:
        """
        Create PyTorch DataLoaders for training and validation.
        
        Args:
            processed_data: Dictionary containing processed data
            batch_size: Batch size (if None, uses config)
            
        Returns:
            Dictionary containing DataLoaders
        """
        # Use BERT model's data loader creation method
        return self.models['bert'].create_data_loaders(processed_data, batch_size)
    
    def train_bert_model(self, train_loader: DataLoader, val_loader: DataLoader, 
                        num_classes: int, num_epochs: int = None) -> Dict[str, Any]:
        """
        Train BERT model.
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            num_classes: Number of emotion classes
            num_epochs: Number of epochs (if None, uses config)
            
        Returns:
            Dictionary containing training results
        """
        result = self.models['bert'].train(train_loader, val_loader, num_classes, num_epochs)
        
        # Update best model if this one is better
        if result['best_val_f1'] > self.best_score:
            self.best_score = result['best_val_f1']
            self.best_model = self.models['bert']
            self.best_model_name = 'bert'
        
        # Store training history
        self.training_history['bert'] = result['training_history']
        
        return result
    
    def train_lstm_model(self, train_loader: DataLoader, val_loader: DataLoader,
                        vocab_size: int, num_classes: int, num_epochs: int = None) -> Dict[str, Any]:
        """
        Train LSTM model.
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            vocab_size: Size of vocabulary
            num_classes: Number of emotion classes
            num_epochs: Number of epochs (if None, uses config)
            
        Returns:
            Dictionary containing training results
        """
        result = self.models['lstm'].train(train_loader, val_loader, vocab_size, num_classes, num_epochs)
        
        # Update best model if this one is better
        if result['best_val_f1'] > self.best_score:
            self.best_score = result['best_val_f1']
            self.best_model = self.models['lstm']
            self.best_model_name = 'lstm'
        
        # Store training history
        self.training_history['lstm'] = result['training_history']
        
        return result
    
    def evaluate_model(self, model_name: str, test_loader: DataLoader) -> Dict[str, Any]:
        """
        Evaluate a specific model on test data.
        
        Args:
            model_name: Name of the model to evaluate
            test_loader: Test DataLoader
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        return self.models[model_name].evaluate(test_loader)
    
    def save_models(self):
        """
        Save all trained models to disk.
        """
        logger.info("Saving deep learning models...")
        
        for model_name, model_instance in self.models.items():
            if model_instance.trained:
                model_instance.save_model()
        
        logger.info("All deep learning models saved")
    
    def load_models(self):
        """
        Load all trained models from disk.
        """
        logger.info("Loading deep learning models...")
        
        for model_name, model_instance in self.models.items():
            try:
                model_instance.load_model()
                logger.info(f"{model_name} loaded successfully")
            except FileNotFoundError:
                logger.warning(f"{model_name} model file not found, skipping...")
            except Exception as e:
                logger.error(f"Error loading {model_name}: {e}")
        
        # Determine best model
        best_score = 0
        best_model_name = None
        for model_name, model_instance in self.models.items():
            if model_instance.trained and model_instance.best_score > best_score:
                best_score = model_instance.best_score
                best_model_name = model_name
        
        if best_model_name:
            self.best_model = self.models[best_model_name]
            self.best_model_name = best_model_name
            self.best_score = best_score
            logger.info(f"Best deep learning model ({best_model_name}) loaded")
    
    def plot_training_history(self, model_name: str, save_path: str = None):
        """
        Plot training history for a model.
        
        Args:
            model_name: Name of the model
            save_path: Path to save the plot (optional)
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        return self.models[model_name].plot_training_history(save_path)


def main():
    """Test the deep learning models functionality."""
    from data_loader import EmotionDataLoader
    from preprocessing import TextPreprocessor
    
    # Load and preprocess data
    loader = EmotionDataLoader()
    data_dict = loader.load_dataset()
    
    preprocessor = TextPreprocessor()
    processed_data = preprocessor.preprocess_data(data_dict)
    
    # Initialize deep learning models
    deep_models = DeepLearningModels()
    
    # Create data loaders
    data_loaders = deep_models.create_data_loaders(processed_data)
    
    # Get number of classes
    num_classes = len(set(processed_data['train']['labels']))
    
    # Train BERT model
    bert_results = deep_models.train_bert_model(
        data_loaders['train'],
        data_loaders['validation'],
        num_classes
    )
    
    print(f"\nBERT training completed!")
    print(f"Best validation F1: {bert_results['best_val_f1']:.4f}")
    
    # Save models
    deep_models.save_models()
    
    print(f"\nDeep learning models test completed successfully!")


if __name__ == "__main__":
    main()
