import logging
import os
import pickle
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import joblib
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RandomForestModel:
    """
    Dedicated Random Forest model for emotion classification.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the Random Forest model.
        
        Args:
            config_path: Path to the configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.best_params = None
        self.best_score = 0
        self.cv_scores = None
        self.trained = False
        self.feature_importances_ = None
        
        # Create models directory
        os.makedirs(self.config['paths']['models_dir'], exist_ok=True)
    
    def initialize_model(self) -> RandomForestClassifier:
        """
        Initialize the Random Forest model with default parameters.
        
        Returns:
            Initialized RandomForestClassifier model
        """
        logger.info("Initializing Random Forest model...")
        
        self.model = RandomForestClassifier(
            random_state=self.config['random_seed']
        )
        
        logger.info("Random Forest model initialized")
        return self.model
    
    def get_parameter_grid(self) -> Dict[str, list]:
        """
        Get the parameter grid for hyperparameter tuning.
        
        Returns:
            Dictionary containing parameter grid
        """
        return {
            'n_estimators': self.config['classical_models']['random_forest']['n_estimators'],
            'max_depth': self.config['classical_models']['random_forest']['max_depth'],
            'min_samples_split': self.config['classical_models']['random_forest']['min_samples_split'],
            'random_state': [self.config['random_seed']]
        }
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray = None, y_val: np.ndarray = None) -> Dict[str, Any]:
        """
        Train the Random Forest model using GridSearchCV.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dictionary containing training results
        """
        logger.info("Training Random Forest model...")
        
        if self.model is None:
            self.initialize_model()
        
        # Perform grid search
        grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=self.get_parameter_grid(),
            cv=5,
            scoring='f1_macro',
            n_jobs=-1,
            verbose=1
        )
        
        # Fit the model
        grid_search.fit(X_train, y_train)
        
        # Store results
        self.best_params = grid_search.best_params_
        self.model = grid_search.best_estimator_
        self.cv_scores = grid_search.cv_results_
        self.best_score = grid_search.best_score_
        self.trained = True
        
        # Store feature importances
        self.feature_importances_ = self.model.feature_importances_
        
        # Evaluate on validation set if provided
        val_score = None
        if X_val is not None and y_val is not None:
            val_predictions = grid_search.predict(X_val)
            val_score = f1_score(y_val, val_predictions, average='macro')
        
        logger.info(f"Random Forest training completed. Best CV score: {grid_search.best_score_:.4f}")
        if val_score:
            logger.info(f"Random Forest validation score: {val_score:.4f}")
        
        return {
            'model_name': 'random_forest',
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_,
            'val_score': val_score,
            'model': grid_search.best_estimator_
        }
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        
        # Calculate metrics
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')
        
        # Generate classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        # Generate confusion matrix
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        results = {
            'model_name': 'random_forest',
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'classification_report': class_report,
            'confusion_matrix': conf_matrix,
            'predictions': y_pred
        }
        
        logger.info(f"Random Forest evaluation completed. F1-macro: {f1_macro:.4f}")
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Features to predict
            
        Returns:
            Array of predictions
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Make probability predictions using the trained model.
        
        Args:
            X: Features to predict
            
        Returns:
            Array of prediction probabilities
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        return self.model.predict_proba(X)
    
    def get_feature_importances(self) -> np.ndarray:
        """
        Get feature importances from the trained model.
        
        Returns:
            Array of feature importances
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        return self.model.feature_importances_
    
    def get_top_features(self, feature_names: list = None, top_k: int = 20) -> Dict[str, float]:
        """
        Get top K most important features.
        
        Args:
            feature_names: List of feature names (if None, uses indices)
            top_k: Number of top features to return
            
        Returns:
            Dictionary mapping feature names to importances
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        importances = self.get_feature_importances()
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]
        
        # Get top K features
        top_indices = np.argsort(importances)[-top_k:][::-1]
        
        return {
            feature_names[i]: importances[i] 
            for i in top_indices
        }
    
    def save_model(self, filepath: str = None):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model (if None, uses default)
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        if filepath is None:
            filepath = os.path.join(self.config['paths']['models_dir'], 'random_forest.pkl')
        
        joblib.dump(self.model, filepath)
        logger.info(f"Random Forest model saved to {filepath}")
    
    def load_model(self, filepath: str = None):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to load the model from (if None, uses default)
        """
        if filepath is None:
            filepath = os.path.join(self.config['paths']['models_dir'], 'random_forest.pkl')
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = joblib.load(filepath)
        self.trained = True
        self.feature_importances_ = self.model.feature_importances_
        logger.info(f"Random Forest model loaded from {filepath}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            'model_name': 'random_forest',
            'model_type': 'classical',
            'trained': self.trained,
            'best_score': self.best_score,
            'best_params': self.best_params,
            'algorithm': 'Random Forest Classifier',
            'description': 'Ensemble method using multiple decision trees for emotion classification'
        }


def main():
    """Test the Random Forest model functionality."""
    from data_loader import EmotionDataLoader
    from preprocessing import TextPreprocessor
    
    # Load and preprocess data
    loader = EmotionDataLoader()
    data_dict = loader.load_dataset()
    
    preprocessor = TextPreprocessor()
    processed_data = preprocessor.preprocess_data(data_dict)
    
    # Initialize Random Forest model
    rf_model = RandomForestModel()
    
    # Get training data
    X_train = processed_data['train']['tfidf_features']
    y_train = processed_data['train']['labels']
    
    # Train model
    training_results = rf_model.train(X_train, y_train)
    
    print(f"\nRandom Forest Training Results:")
    print(f"  Best CV Score: {training_results['best_score']:.4f}")
    print(f"  Best Parameters: {training_results['best_params']}")
    
    # Save model
    rf_model.save_model()
    
    print(f"\nRandom Forest model test completed successfully!")


if __name__ == "__main__":
    main()
