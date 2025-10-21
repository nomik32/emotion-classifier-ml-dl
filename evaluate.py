import logging
import os
import sys
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import yaml

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import EmotionDataLoader
from preprocessing import TextPreprocessor
from classical_models import ClassicalModels
from deep_models import DeepLearningModels

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set style for plots
plt.style.use('default')
sns.set_palette("husl")


class ModelEvaluator:
    """
    Comprehensive evaluation of emotion classification models.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the evaluator.
        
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
        
        self.classical_models = None
        self.deep_models = None
        self.processed_data = None
        
        # Create reports directory
        os.makedirs(self.config['paths']['reports_dir'], exist_ok=True)
    
    def load_models_and_data(self):
        """
        Load trained models and processed data.
        """
        logger.info("Loading models and data...")
        
        # Load data
        loader = EmotionDataLoader(self.config)
        data_dict = loader.load_dataset()
        
        # Preprocess data
        preprocessor = TextPreprocessor(self.config)
        self.processed_data = preprocessor.preprocess_data(data_dict)
        
        # Load classical models
        self.classical_models = ClassicalModels(self.config)
        self.classical_models.load_models()
        
        # Load deep learning models
        self.deep_models = DeepLearningModels(self.config)
        self.deep_models.load_models()
        
        logger.info("Models and data loaded successfully")
    
    def evaluate_classical_models(self) -> Dict[str, Any]:
        """
        Evaluate all classical models on test data.
        
        Returns:
            Dictionary containing evaluation results
        """
        logger.info("Evaluating classical models...")
        
        if self.classical_models is None:
            raise ValueError("Classical models not loaded. Call load_models_and_data() first.")
        
        # Get test data
        X_test = self.processed_data['test']['tfidf_features']
        y_test = self.processed_data['test']['labels']
        
        # Evaluate all models
        results = self.classical_models.evaluate_all_models(X_test, y_test)
        
        return results
    
    def evaluate_deep_models(self) -> Dict[str, Any]:
        """
        Evaluate deep learning models on test data.
        
        Returns:
            Dictionary containing evaluation results
        """
        logger.info("Evaluating deep learning models...")
        
        if self.deep_models is None:
            raise ValueError("Deep learning models not loaded. Call load_models_and_data() first.")
        
        # Create test data loader
        test_texts = self.processed_data['test']['texts']
        test_labels = self.processed_data['test']['labels']
        
        # Create dataset and dataloader
        from deep_models import EmotionDataset
        test_dataset = EmotionDataset(
            texts=test_texts,
            labels=test_labels,
            tokenizer=self.deep_models.tokenizer,
            max_length=self.config['max_seq_length']
        )
        
        from torch.utils.data import DataLoader
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config['deep_learning']['batch_size'],
            shuffle=False,
            num_workers=0
        )
        
        # Evaluate each model
        results = {}
        
        for model_name in ['bert', 'lstm']:
            if model_name in self.deep_models.models:
                try:
                    result = self.deep_models.evaluate_model(model_name, test_loader)
                    results[model_name] = result
                except Exception as e:
                    logger.error(f"Error evaluating {model_name}: {e}")
                    results[model_name] = {'error': str(e)}
        
        return results
    
    def plot_confusion_matrix(self, y_true: List[int], y_pred: List[int], 
                            model_name: str, save_path: str = None):
        """
        Plot confusion matrix for a model.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save_path: Path to save the plot
        """
        # Create confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Create labels
        emotion_names = [self.emotion_labels[i] for i in range(len(self.emotion_labels))]
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=emotion_names, yticklabels=emotion_names)
        plt.title(f'Confusion Matrix - {model_name.upper()}')
        plt.xlabel('Predicted Emotion')
        plt.ylabel('True Emotion')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def generate_classification_report(self, y_true: List[int], y_pred: List[int], 
                                    model_name: str) -> str:
        """
        Generate detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            
        Returns:
            Classification report as string
        """
        emotion_names = [self.emotion_labels[i] for i in range(len(self.emotion_labels))]
        
        report = classification_report(
            y_true, y_pred, 
            target_names=emotion_names,
            output_dict=False
        )
        
        return report
    
    def create_model_comparison(self, classical_results: Dict[str, Any], 
                              deep_results: Dict[str, Any]) -> pd.DataFrame:
        """
        Create a comparison table of all models.
        
        Args:
            classical_results: Results from classical models
            deep_results: Results from deep learning models
            
        Returns:
            DataFrame with model comparison
        """
        comparison_data = []
        
        # Add classical models
        for model_name, result in classical_results.items():
            if 'error' not in result:
                comparison_data.append({
                    'Model': f"Classical - {model_name.replace('_', ' ').title()}",
                    'Type': 'Classical ML',
                    'Accuracy': result['classification_report']['accuracy'],
                    'F1-Macro': result['f1_macro'],
                    'F1-Weighted': result['f1_weighted']
                })
        
        # Add deep learning models
        for model_name, result in deep_results.items():
            if 'error' not in result:
                comparison_data.append({
                    'Model': f"Deep Learning - {model_name.upper()}",
                    'Type': 'Deep Learning',
                    'Accuracy': result['accuracy'],
                    'F1-Macro': result['f1_macro'],
                    'F1-Weighted': result['f1_weighted']
                })
        
        return pd.DataFrame(comparison_data)
    
    def print_example_predictions(self, classical_results: Dict[str, Any], 
                                deep_results: Dict[str, Any], 
                                num_examples: int = 5):
        """
        Print example predictions from both model types.
        
        Args:
            classical_results: Results from classical models
            deep_results: Results from deep learning models
            num_examples: Number of examples to show
        """
        print("\n" + "="*80)
        print("EXAMPLE PREDICTIONS")
        print("="*80)
        
        # Get test data
        test_texts = self.processed_data['test']['texts']
        test_labels = self.processed_data['test']['labels']
        
        # Get predictions from best classical model
        best_classical_name = None
        best_classical_score = 0
        classical_predictions = None
        
        for model_name, result in classical_results.items():
            if 'error' not in result and result['f1_macro'] > best_classical_score:
                best_classical_score = result['f1_macro']
                best_classical_name = model_name
                classical_predictions = result['predictions']
        
        # Get predictions from best deep learning model
        best_deep_name = None
        best_deep_score = 0
        deep_predictions = None
        
        for model_name, result in deep_results.items():
            if 'error' not in result and result['f1_macro'] > best_deep_score:
                best_deep_score = result['f1_macro']
                best_deep_name = model_name
                deep_predictions = result['predictions']
        
        # Print examples
        for i in range(min(num_examples, len(test_texts))):
            print(f"\nExample {i+1}:")
            print(f"Text: {test_texts[i]}")
            print(f"True Emotion: {self.emotion_labels[test_labels[i]]}")
            
            if classical_predictions is not None:
                print(f"Classical ({best_classical_name}): {self.emotion_labels[classical_predictions[i]]}")
            
            if deep_predictions is not None:
                print(f"Deep Learning ({best_deep_name}): {self.emotion_labels[deep_predictions[i]]}")
            
            print("-" * 60)
    
    def save_evaluation_report(self, classical_results: Dict[str, Any], 
                             deep_results: Dict[str, Any], 
                             comparison_df: pd.DataFrame):
        """
        Save comprehensive evaluation report.
        
        Args:
            classical_results: Results from classical models
            deep_results: Results from deep learning models
            comparison_df: Model comparison DataFrame
        """
        report_path = os.path.join(self.config['paths']['reports_dir'], 'evaluation_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("EMOTION CLASSIFICATION - EVALUATION REPORT\n")
            f.write("="*50 + "\n\n")
            
            # Model comparison
            f.write("MODEL COMPARISON\n")
            f.write("-"*20 + "\n")
            f.write(comparison_df.to_string(index=False))
            f.write("\n\n")
            
            # Classical models details
            f.write("CLASSICAL MODELS DETAILS\n")
            f.write("-"*25 + "\n")
            for model_name, result in classical_results.items():
                if 'error' not in result:
                    f.write(f"\n{model_name.upper()}:\n")
                    f.write(f"Accuracy: {result['classification_report']['accuracy']:.4f}\n")
                    f.write(f"F1-Macro: {result['f1_macro']:.4f}\n")
                    f.write(f"F1-Weighted: {result['f1_weighted']:.4f}\n")
            
            # Deep learning models details
            f.write("\n\nDEEP LEARNING MODELS DETAILS\n")
            f.write("-"*30 + "\n")
            for model_name, result in deep_results.items():
                if 'error' not in result:
                    f.write(f"\n{model_name.upper()}:\n")
                    f.write(f"Accuracy: {result['accuracy']:.4f}\n")
                    f.write(f"F1-Macro: {result['f1_macro']:.4f}\n")
                    f.write(f"F1-Weighted: {result['f1_weighted']:.4f}\n")
        
        logger.info(f"Evaluation report saved to {report_path}")
    
    def run_comprehensive_evaluation(self) -> Dict[str, Any]:
        """
        Run comprehensive evaluation of all models.
        
        Returns:
            Dictionary containing all evaluation results
        """
        logger.info("Starting comprehensive evaluation...")
        
        # Load models and data
        self.load_models_and_data()
        
        # Evaluate classical models
        classical_results = self.evaluate_classical_models()
        
        # Evaluate deep learning models
        deep_results = self.evaluate_deep_models()
        
        # Create model comparison
        comparison_df = self.create_model_comparison(classical_results, deep_results)
        
        # Print results
        print("\n" + "="*80)
        print("COMPREHENSIVE MODEL EVALUATION RESULTS")
        print("="*80)
        
        print("\nMODEL COMPARISON:")
        print(comparison_df.to_string(index=False))
        
        # Print example predictions
        self.print_example_predictions(classical_results, deep_results)
        
        # Generate confusion matrices
        logger.info("Generating confusion matrices...")
        
        # Classical models confusion matrices
        for model_name, result in classical_results.items():
            if 'error' not in result:
                cm_path = os.path.join(self.config['paths']['reports_dir'], 
                                     f'confusion_matrix_{model_name}.png')
                self.plot_confusion_matrix(
                    self.processed_data['test']['labels'],
                    result['predictions'],
                    f"Classical - {model_name}",
                    cm_path
                )
        
        # Deep learning models confusion matrices
        for model_name, result in deep_results.items():
            if 'error' not in result:
                cm_path = os.path.join(self.config['paths']['reports_dir'], 
                                     f'confusion_matrix_{model_name}.png')
                self.plot_confusion_matrix(
                    self.processed_data['test']['labels'],
                    result['predictions'],
                    f"Deep Learning - {model_name}",
                    cm_path
                )
        
        # Save evaluation report
        self.save_evaluation_report(classical_results, deep_results, comparison_df)
        
        # Determine best overall model
        best_model_name = None
        best_score = 0
        best_type = None
        
        for model_name, result in classical_results.items():
            if 'error' not in result and result['f1_macro'] > best_score:
                best_score = result['f1_macro']
                best_model_name = model_name
                best_type = 'Classical'
        
        for model_name, result in deep_results.items():
            if 'error' not in result and result['f1_macro'] > best_score:
                best_score = result['f1_macro']
                best_model_name = model_name
                best_type = 'Deep Learning'
        
        print(f"\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)
        print(f"Best Model: {best_type} - {best_model_name}")
        print(f"Best F1-Score: {best_score:.4f}")
        print(f"Reports saved to: {self.config['paths']['reports_dir']}")
        
        return {
            'classical_results': classical_results,
            'deep_results': deep_results,
            'comparison_df': comparison_df,
            'best_model_name': best_model_name,
            'best_score': best_score,
            'best_type': best_type
        }


def main():
    """Main function for evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate emotion classification models')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    try:
        # Run evaluation
        evaluator = ModelEvaluator(args.config)
        results = evaluator.run_comprehensive_evaluation()
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        raise


if __name__ == "__main__":
    main()
