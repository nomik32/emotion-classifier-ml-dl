import logging
import os
import sys
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import yaml

# Import individual model classes
from logistic_regression_model import LogisticRegressionModel
from linear_svc_model import LinearSVCModel
from random_forest_model import RandomForestModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClassicalModels:
    """
    Orchestrates classical machine learning models for emotion classification.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the classical models orchestrator.
        
        Args:
            config_path: Path to the configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize individual model instances
        self.models = {
            'logistic_regression': LogisticRegressionModel(config_path),
            'linear_svc': LinearSVCModel(config_path),
            'random_forest': RandomForestModel(config_path)
        }
        
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        
        # Create models directory
        os.makedirs(self.config['paths']['models_dir'], exist_ok=True)
    
    def initialize_models(self) -> Dict[str, Any]:
        """
        Initialize all classical models.
        
        Returns:
            Dictionary containing initialized models
        """
        logger.info("Initializing classical models...")
        
        for model_name, model_instance in self.models.items():
            model_instance.initialize_model()
        
        logger.info(f"Initialized {len(self.models)} classical models")
        return self.models
    
    def train_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray, 
                   X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict[str, Any]:
        """
        Train a specific model.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dictionary containing training results
        """
        logger.info(f"Training {model_name}...")
        
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found. Available models: {list(self.models.keys())}")
        
        model_instance = self.models[model_name]
        
        # Train the model
        result = model_instance.train(X_train, y_train, X_val, y_val)
        
        # Update best model if this one is better
        if result['best_score'] > self.best_score:
            self.best_score = result['best_score']
            self.best_model = model_instance
            self.best_model_name = model_name
        
        logger.info(f"{model_name} training completed. Best CV score: {result['best_score']:.4f}")
        
        return result
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict[str, Any]:
        """
        Train all classical models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dictionary containing training results for all models
        """
        logger.info("Training all classical models...")
        
        results = {}
        
        for model_name in self.models.keys():
            try:
                result = self.train_model(model_name, X_train, y_train, X_val, y_val)
                results[model_name] = result
                    
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        logger.info(f"All models trained. Best model: {self.best_model_name} (F1: {self.best_score:.4f})")
        return results
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate a specific model on test data.
        
        Args:
            model_name: Name of the model to evaluate
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model_instance = self.models[model_name]
        
        # Evaluate the model
        result = model_instance.evaluate(X_test, y_test)
        
        logger.info(f"{model_name} evaluation completed. F1-macro: {result['f1_macro']:.4f}")
        return result
    
    def evaluate_all_models(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate all trained models on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary containing evaluation results for all models
        """
        logger.info("Evaluating all classical models...")
        
        results = {}
        
        for model_name in self.models.keys():
            try:
                result = self.evaluate_model(model_name, X_test, y_test)
                results[model_name] = result
            except Exception as e:
                logger.error(f"Error evaluating {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def save_models(self):
        """
        Save all trained models to disk.
        """
        logger.info("Saving classical models...")
        
        for model_name, model_instance in self.models.items():
            if model_instance.trained:
                model_instance.save_model()
        
        # Save best model separately
        if self.best_model is not None:
            best_model_path = os.path.join(self.config['paths']['models_dir'], 'best_classical.pkl')
            self.best_model.save_model(best_model_path)
            logger.info(f"Best classical model ({self.best_model_name}) saved to {best_model_path}")
    
    def load_models(self):
        """
        Load all trained models from disk.
        """
        logger.info("Loading classical models...")
        
        for model_name, model_instance in self.models.items():
            try:
                model_instance.load_model()
                logger.info(f"{model_name} loaded successfully")
            except FileNotFoundError:
                logger.warning(f"{model_name} model file not found, skipping...")
            except Exception as e:
                logger.error(f"Error loading {model_name}: {e}")
        
        # Load best model
        best_model_path = os.path.join(self.config['paths']['models_dir'], 'best_classical.pkl')
        if os.path.exists(best_model_path):
            # Find which model is the best by checking scores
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
                logger.info(f"Best classical model ({best_model_name}) loaded")
    
    def get_model_summary(self) -> pd.DataFrame:
        """
        Get a summary of all trained models.
        
        Returns:
            DataFrame with model performance summary
        """
        summary_data = []
        
        for model_name, model_instance in self.models.items():
            if model_instance.trained:
                summary_data.append({
                    'Model': model_name,
                    'Best_CV_Score': model_instance.best_score,
                    'Best_Params': str(model_instance.best_params),
                    'Val_Score': getattr(model_instance, 'val_score', 'N/A')
                })
        
        return pd.DataFrame(summary_data)
    
    def predict(self, X: np.ndarray, model_name: str = None) -> np.ndarray:
        """
        Make predictions using a specific model or the best model.
        
        Args:
            X: Features to predict
            model_name: Name of the model to use (if None, uses best model)
            
        Returns:
            Array of predictions
        """
        if model_name is None:
            if self.best_model is None:
                raise ValueError("No best model available. Train models first.")
            return self.best_model.predict(X)
        
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model_instance = self.models[model_name]
        if not model_instance.trained:
            raise ValueError(f"Model {model_name} has not been trained yet")
        
        return model_instance.predict(X)


def main():
    """Test the classical models functionality."""
    from data_loader import EmotionDataLoader
    from preprocessing import TextPreprocessor
    
    # Load and preprocess data
    loader = EmotionDataLoader()
    data_dict = loader.load_dataset()
    
    preprocessor = TextPreprocessor()
    processed_data = preprocessor.preprocess_data(data_dict)
    
    # Initialize classical models
    classical_models = ClassicalModels()
    classical_models.initialize_models()
    
    # Get training data
    X_train = processed_data['train']['tfidf_features']
    y_train = processed_data['train']['labels']
    
    # Train all models
    training_results = classical_models.train_all_models(X_train, y_train)
    
    # Print training results
    print("\n" + "="*50)
    print("CLASSICAL MODELS TRAINING RESULTS")
    print("="*50)
    
    for model_name, result in training_results.items():
        if 'error' not in result:
            print(f"\n{model_name.upper()}:")
            print(f"  Best CV Score: {result['best_score']:.4f}")
            print(f"  Best Params: {result['best_params']}")
    
    # Save models
    classical_models.save_models()
    
    print(f"\nClassical models test completed successfully!")
    print(f"Best model: {classical_models.best_model_name} (F1: {classical_models.best_score:.4f})")


if __name__ == "__main__":
    main()
