import logging
import os
import sys
from typing import Union, List, Dict, Any, Optional
import numpy as np
import pandas as pd
import torch
import joblib
import yaml
from transformers import AutoTokenizer

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocessing import TextPreprocessor
from classical_models import ClassicalModels
from deep_models import DeepLearningModels

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmotionPredictor:
    """
    Utility class for making emotion predictions using trained models.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the emotion predictor.
        
        Args:
            config_path: Path to the configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.emotion_labels = {
            0: 'sadness',
            1: 'joy', 
            2: 'love',
            3: 'anger',
            4: 'fear',
            5: 'surprise'
        }
        
        self.preprocessor = None
        self.classical_models = None
        self.deep_models = None
        self.tokenizer = None
        
        # Load components
        self._load_components()
    
    def _load_components(self):
        """
        Load all necessary components for prediction.
        """
        logger.info("Loading prediction components...")
        
        # Load preprocessor
        self.preprocessor = TextPreprocessor(self.config)
        self.preprocessor.load_preprocessors()
        
        # Load classical models
        self.classical_models = ClassicalModels(self.config)
        self.classical_models.load_models()
        
        # Load deep learning models
        self.deep_models = DeepLearningModels(self.config)
        self.deep_models.load_models()
        
        # Load tokenizer
        tokenizer_path = os.path.join(self.config['paths']['models_dir'], 'bert_tokenizer')
        if os.path.exists(tokenizer_path):
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        logger.info("Prediction components loaded successfully")
    
    def predict_text(self, text: str, model_type: str = "bert") -> Dict[str, Any]:
        """
        Predict emotion for a single text using specified model type.
        
        Args:
            text: Input text string
            model_type: Type of model to use ("bert", "lstm", "logistic_regression", 
                      "linear_svc", "random_forest", or "best")
            
        Returns:
            Dictionary containing prediction results
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string")
        
        text = text.strip()
        
        if model_type == "best":
            # Use the best available model
            model_type = self._get_best_model_type()
        
        if model_type in ["logistic_regression", "linear_svc", "random_forest"]:
            return self._predict_classical(text, model_type)
        elif model_type in ["bert", "lstm"]:
            return self._predict_deep(text, model_type)
        else:
            raise ValueError(f"Unknown model type: {model_type}. "
                           f"Available types: bert, lstm, logistic_regression, "
                           f"linear_svc, random_forest, best")
    
    def _predict_classical(self, text: str, model_name: str) -> Dict[str, Any]:
        """
        Predict using classical ML models.
        
        Args:
            text: Input text
            model_name: Name of the classical model
            
        Returns:
            Dictionary containing prediction results
        """
        if self.classical_models is None:
            raise ValueError("Classical models not loaded")
        
        if model_name not in self.classical_models.models:
            raise ValueError(f"Model {model_name} not found")
        
        model_info = self.classical_models.models[model_name]
        if model_info['best_model'] is None:
            raise ValueError(f"Model {model_name} has not been trained")
        
        # Preprocess text
        tfidf_features = self.preprocessor.tfidf_vectorizer.transform([text])
        
        # Make prediction
        prediction = model_info['best_model'].predict(tfidf_features)[0]
        prediction_proba = None
        
        # Get prediction probabilities if available
        if hasattr(model_info['best_model'], 'predict_proba'):
            prediction_proba = model_info['best_model'].predict_proba(tfidf_features)[0]
        
        return {
            'text': text,
            'model_type': 'classical',
            'model_name': model_name,
            'predicted_emotion': self.emotion_labels[prediction],
            'predicted_label': prediction,
            'confidence': prediction_proba[prediction] if prediction_proba is not None else None,
            'all_probabilities': {
                self.emotion_labels[i]: prob 
                for i, prob in enumerate(prediction_proba)
            } if prediction_proba is not None else None
        }
    
    def _predict_deep(self, text: str, model_name: str) -> Dict[str, Any]:
        """
        Predict using deep learning models.
        
        Args:
            text: Input text
            model_name: Name of the deep learning model
            
        Returns:
            Dictionary containing prediction results
        """
        if self.deep_models is None:
            raise ValueError("Deep learning models not loaded")
        
        if model_name not in self.deep_models.models:
            raise ValueError(f"Model {model_name} not found")
        
        if self.tokenizer is None:
            raise ValueError("Tokenizer not loaded")
        
        model_info = self.deep_models.models[model_name]
        model = model_info['model']
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.config['max_seq_length'],
            return_tensors='pt'
        )
        
        # Move to device
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Make prediction
        model.eval()
        with torch.no_grad():
            if model_name == 'bert':
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            else:  # LSTM
                outputs = model(input_ids=input_ids)
            
            logits = outputs['logits']
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        return {
            'text': text,
            'model_type': 'deep_learning',
            'model_name': model_name,
            'predicted_emotion': self.emotion_labels[prediction],
            'predicted_label': prediction,
            'confidence': confidence,
            'all_probabilities': {
                self.emotion_labels[i]: prob.item() 
                for i, prob in enumerate(probabilities[0])
            }
        }
    
    def _get_best_model_type(self) -> str:
        """
        Determine the best available model type.
        
        Returns:
            Name of the best model type
        """
        # Check if we have evaluation results
        reports_dir = self.config['paths']['reports_dir']
        report_path = os.path.join(reports_dir, 'evaluation_report.txt')
        
        if os.path.exists(report_path):
            # Try to parse the evaluation report to find the best model
            try:
                with open(report_path, 'r') as f:
                    content = f.read()
                    if 'Best Model:' in content:
                        lines = content.split('\n')
                        for line in lines:
                            if 'Best Model:' in line:
                                best_model_line = line.split('Best Model:')[1].strip()
                                if 'Deep Learning' in best_model_line:
                                    return 'bert'  # Default to BERT for deep learning
                                elif 'Classical' in best_model_line:
                                    return 'logistic_regression'  # Default to logistic regression
            except Exception as e:
                logger.warning(f"Could not parse evaluation report: {e}")
        
        # Default fallback
        if self.deep_models and 'bert' in self.deep_models.models:
            return 'bert'
        elif self.classical_models and 'logistic_regression' in self.classical_models.models:
            return 'logistic_regression'
        else:
            raise ValueError("No trained models available")
    
    def predict_batch(self, texts: List[str], model_type: str = "bert") -> List[Dict[str, Any]]:
        """
        Predict emotions for a batch of texts.
        
        Args:
            texts: List of input text strings
            model_type: Type of model to use
            
        Returns:
            List of prediction dictionaries
        """
        if not isinstance(texts, list):
            raise ValueError("Input must be a list of strings")
        
        if not texts:
            return []
        
        predictions = []
        for text in texts:
            try:
                prediction = self.predict_text(text, model_type)
                predictions.append(prediction)
            except Exception as e:
                logger.error(f"Error predicting text '{text[:50]}...': {e}")
                predictions.append({
                    'text': text,
                    'error': str(e),
                    'predicted_emotion': None
                })
        
        return predictions
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about available models.
        
        Returns:
            Dictionary containing model information
        """
        info = {
            'available_models': [],
            'classical_models': {},
            'deep_learning_models': {}
        }
        
        # Classical models
        if self.classical_models:
            for model_name, model_info in self.classical_models.models.items():
                if model_info['best_model'] is not None:
                    info['available_models'].append(f"classical_{model_name}")
                    info['classical_models'][model_name] = {
                        'trained': True,
                        'best_score': model_info.get('best_score', 'N/A')
                    }
        
        # Deep learning models
        if self.deep_models:
            for model_name, model_info in self.deep_models.models.items():
                if model_info['model'] is not None:
                    info['available_models'].append(f"deep_{model_name}")
                    info['deep_learning_models'][model_name] = {
                        'trained': True,
                        'best_score': model_info.get('best_val_f1', 'N/A')
                    }
        
        return info
    
    def interactive_prediction(self):
        """
        Interactive prediction mode for testing.
        """
        print("\n" + "="*60)
        print("EMOTION CLASSIFICATION - INTERACTIVE MODE")
        print("="*60)
        print("Enter text to predict emotion (type 'quit' to exit)")
        print("Available models: bert, lstm, logistic_regression, linear_svc, random_forest, best")
        print("-"*60)
        
        while True:
            try:
                text = input("\nEnter text: ").strip()
                
                if text.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not text:
                    print("Please enter some text.")
                    continue
                
                model_type = input("Model type (default: best): ").strip()
                if not model_type:
                    model_type = "best"
                
                prediction = self.predict_text(text, model_type)
                
                print(f"\nPrediction Results:")
                print(f"Text: {prediction['text']}")
                print(f"Model: {prediction['model_type']} - {prediction['model_name']}")
                print(f"Predicted Emotion: {prediction['predicted_emotion']}")
                if prediction.get('confidence'):
                    print(f"Confidence: {prediction['confidence']:.4f}")
                
                if prediction.get('all_probabilities'):
                    print(f"\nAll Probabilities:")
                    for emotion, prob in prediction['all_probabilities'].items():
                        print(f"  {emotion}: {prob:.4f}")
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


def predict_text(text: str, model_type: str = "bert", config_path: str = "config.yaml") -> str:
    """
    Simple function to predict emotion for a single text.
    
    Args:
        text: Input text string
        model_type: Type of model to use
        config_path: Path to configuration file
        
    Returns:
        Predicted emotion as string
    """
    predictor = EmotionPredictor(config_path)
    result = predictor.predict_text(text, model_type)
    return result['predicted_emotion']


def main():
    """Main function for testing the predictor."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Emotion classification predictor')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--interactive', action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--text', type=str,
                       help='Text to predict emotion for')
    parser.add_argument('--model', type=str, default='best',
                       help='Model type to use')
    
    args = parser.parse_args()
    
    try:
        predictor = EmotionPredictor(args.config)
        
        if args.interactive:
            predictor.interactive_prediction()
        elif args.text:
            result = predictor.predict_text(args.text, args.model)
            print(f"Text: {result['text']}")
            print(f"Predicted Emotion: {result['predicted_emotion']}")
            if result.get('confidence'):
                print(f"Confidence: {result['confidence']:.4f}")
        else:
            # Show model info
            info = predictor.get_model_info()
            print("Available Models:")
            for model in info['available_models']:
                print(f"  - {model}")
            
            print(f"\nUse --interactive for interactive mode or --text 'your text' for prediction")
    
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
