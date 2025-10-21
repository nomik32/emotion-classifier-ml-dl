import logging
import os
import sys
import argparse
import time
from typing import Dict, Any
import yaml

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_loader import EmotionDataLoader
from preprocessing import TextPreprocessor
from classical_models import ClassicalModels
from deep_models import DeepLearningModels
from evaluate import ModelEvaluator
from utils import EmotionPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('emotion_classification.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EmotionClassificationPipeline:
    """
    Main pipeline for emotion classification project.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the pipeline.
        
        Args:
            config_path: Path to the configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.results = {}
        
        # Create necessary directories
        self._create_directories()
    
    def _create_directories(self):
        """
        Create necessary directories for the project.
        """
        directories = [
            self.config['paths']['data_dir'],
            self.config['paths']['processed_dir'],
            self.config['paths']['models_dir'],
            self.config['paths']['reports_dir']
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            logger.info(f"Created directory: {directory}")
    
    def run_full_pipeline(self, skip_training: bool = False) -> Dict[str, Any]:
        """
        Run the complete emotion classification pipeline.
        
        Args:
            skip_training: Whether to skip training and only evaluate existing models
            
        Returns:
            Dictionary containing all pipeline results
        """
        logger.info("Starting emotion classification pipeline...")
        start_time = time.time()
        
        try:
            # Step 1: Data Loading and Preprocessing
            logger.info("Step 1: Loading and preprocessing data...")
            data_results = self._load_and_preprocess_data()
            self.results['data'] = data_results
            
            if not skip_training:
                # Step 2: Train Classical Models
                logger.info("Step 2: Training classical models...")
                classical_results = self._train_classical_models()
                self.results['classical_training'] = classical_results
                
                # Step 3: Train Deep Learning Models
                logger.info("Step 3: Training deep learning models...")
                deep_results = self._train_deep_models()
                self.results['deep_training'] = deep_results
            
            # Step 4: Evaluation
            logger.info("Step 4: Evaluating all models...")
            evaluation_results = self._evaluate_models()
            self.results['evaluation'] = evaluation_results
            
            # Step 5: Generate Final Report
            logger.info("Step 5: Generating final report...")
            final_report = self._generate_final_report()
            self.results['final_report'] = final_report
            
            # Calculate total time
            total_time = time.time() - start_time
            logger.info(f"Pipeline completed successfully in {total_time:.2f} seconds")
            
            return self.results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise
    
    def _load_and_preprocess_data(self) -> Dict[str, Any]:
        """
        Load and preprocess the emotion dataset.
        
        Returns:
            Dictionary containing data loading results
        """
        # Load data
        loader = EmotionDataLoader(self.config)
        data_dict = loader.load_dataset()
        
        # Print dataset information
        loader.print_data_info(data_dict)
        
        # Preprocess data
        preprocessor = TextPreprocessor(self.config)
        processed_data = preprocessor.preprocess_data(data_dict)
        
        # Save processed data
        loader.save_processed_data()
        
        return {
            'dataset_info': loader.get_data_statistics(data_dict),
            'preprocessing_info': preprocessor.get_feature_info(processed_data)
        }
    
    def _train_classical_models(self) -> Dict[str, Any]:
        """
        Train classical machine learning models.
        
        Returns:
            Dictionary containing classical training results
        """
        # Load processed data
        loader = EmotionDataLoader(self.config)
        processed_data = loader.load_processed_data()
        
        # Initialize and train classical models
        classical_models = ClassicalModels(self.config)
        classical_models.initialize_models()
        
        # Prepare training data
        X_train = processed_data['train']['tfidf_features']
        y_train = processed_data['train']['labels']
        
        # Train all models
        training_results = classical_models.train_all_models(X_train, y_train)
        
        # Save models
        classical_models.save_models()
        
        return {
            'training_results': training_results,
            'best_model_name': classical_models.best_model_name,
            'best_score': classical_models.best_score
        }
    
    def _train_deep_models(self) -> Dict[str, Any]:
        """
        Train deep learning models.
        
        Returns:
            Dictionary containing deep learning training results
        """
        # Load processed data
        loader = EmotionDataLoader(self.config)
        processed_data = loader.load_processed_data()
        
        # Initialize deep learning models
        deep_models = DeepLearningModels(self.config)
        
        # Create data loaders
        data_loaders = deep_models.create_data_loaders(processed_data)
        
        # Get number of classes
        num_classes = len(set(processed_data['train']['labels']))
        
        training_results = {}
        
        # Train BERT model
        try:
            logger.info("Training BERT model...")
            bert_results = deep_models.train_bert_model(
                data_loaders['train'],
                data_loaders['validation'],
                num_classes
            )
            training_results['bert'] = bert_results
        except Exception as e:
            logger.error(f"Error training BERT: {e}")
            training_results['bert'] = {'error': str(e)}
        
        # Train LSTM model
        try:
            logger.info("Training LSTM model...")
            vocab_size = 30000  # Simplified approach
            lstm_results = deep_models.train_lstm_model(
                data_loaders['train'],
                data_loaders['validation'],
                vocab_size,
                num_classes
            )
            training_results['lstm'] = lstm_results
        except Exception as e:
            logger.error(f"Error training LSTM: {e}")
            training_results['lstm'] = {'error': str(e)}
        
        # Save models
        deep_models.save_models()
        
        return {
            'training_results': training_results
        }
    
    def _evaluate_models(self) -> Dict[str, Any]:
        """
        Evaluate all trained models.
        
        Returns:
            Dictionary containing evaluation results
        """
        evaluator = ModelEvaluator(self.config)
        evaluation_results = evaluator.run_comprehensive_evaluation()
        
        return evaluation_results
    
    def _generate_final_report(self) -> Dict[str, Any]:
        """
        Generate final comprehensive report.
        
        Returns:
            Dictionary containing final report
        """
        report_path = os.path.join(self.config['paths']['reports_dir'], 'final_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("EMOTION CLASSIFICATION PROJECT - FINAL REPORT\n")
            f.write("="*60 + "\n\n")
            
            f.write("PROJECT OVERVIEW\n")
            f.write("-"*20 + "\n")
            f.write("This project implements emotion classification using both classical\n")
            f.write("machine learning and deep learning approaches on the dair-ai/emotion\n")
            f.write("dataset from Hugging Face.\n\n")
            
            f.write("MODELS IMPLEMENTED\n")
            f.write("-"*20 + "\n")
            f.write("Classical ML Models:\n")
            f.write("  - Logistic Regression\n")
            f.write("  - Linear SVC\n")
            f.write("  - Random Forest\n\n")
            
            f.write("Deep Learning Models:\n")
            f.write("  - BERT (bert-base-uncased)\n")
            f.write("  - LSTM\n\n")
            
            # Add evaluation results if available
            if 'evaluation' in self.results:
                eval_results = self.results['evaluation']
                f.write("EVALUATION RESULTS\n")
                f.write("-"*20 + "\n")
                f.write(f"Best Model: {eval_results.get('best_type', 'N/A')} - {eval_results.get('best_model_name', 'N/A')}\n")
                f.write(f"Best F1-Score: {eval_results.get('best_score', 'N/A'):.4f}\n\n")
            
            f.write("FILES GENERATED\n")
            f.write("-"*20 + "\n")
            f.write("Models:\n")
            f.write("  - models/best_classical.pkl\n")
            f.write("  - models/bert_best.pt\n")
            f.write("  - models/lstm_best.pt\n")
            f.write("  - models/tfidf_vectorizer.pkl\n")
            f.write("  - models/label_encoder.pkl\n")
            f.write("  - models/bert_tokenizer/\n\n")
            
            f.write("Reports:\n")
            f.write("  - reports/evaluation_report.txt\n")
            f.write("  - reports/confusion_matrix_*.png\n")
            f.write("  - reports/*_training_history.png\n")
            f.write("  - reports/final_report.txt\n\n")
            
            f.write("USAGE\n")
            f.write("-"*20 + "\n")
            f.write("To make predictions:\n")
            f.write("  python utils.py --text 'Your text here' --model best\n\n")
            
            f.write("To run interactive mode:\n")
            f.write("  python utils.py --interactive\n\n")
            
            f.write("To evaluate existing models:\n")
            f.write("  python evaluate.py\n\n")
        
        logger.info(f"Final report saved to {report_path}")
        
        return {
            'report_path': report_path,
            'summary': {
                'best_model': self.results.get('evaluation', {}).get('best_model_name', 'N/A'),
                'best_score': self.results.get('evaluation', {}).get('best_score', 'N/A'),
                'models_trained': len(self.results.get('classical_training', {}).get('training_results', {})) + 
                                len(self.results.get('deep_training', {}).get('training_results', {}))
            }
        }
    
    def print_summary(self):
        """
        Print a summary of the pipeline results.
        """
        print("\n" + "="*80)
        print("EMOTION CLASSIFICATION PIPELINE - SUMMARY")
        print("="*80)
        
        if 'evaluation' in self.results:
            eval_results = self.results['evaluation']
            print(f"Best Model: {eval_results.get('best_type', 'N/A')} - {eval_results.get('best_model_name', 'N/A')}")
            print(f"Best F1-Score: {eval_results.get('best_score', 'N/A'):.4f}")
        
        if 'final_report' in self.results:
            summary = self.results['final_report']['summary']
            print(f"Models Trained: {summary['models_trained']}")
        
        print(f"\nResults saved to: {self.config['paths']['reports_dir']}")
        print(f"Models saved to: {self.config['paths']['models_dir']}")
        
        print("\n" + "="*80)


def main():
    """Main function for the emotion classification pipeline."""
    parser = argparse.ArgumentParser(description='Emotion Classification Pipeline')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training and only evaluate existing models')
    parser.add_argument('--classical-only', action='store_true',
                       help='Train only classical models')
    parser.add_argument('--deep-only', action='store_true',
                       help='Train only deep learning models')
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = EmotionClassificationPipeline(args.config)
        
        if args.classical_only:
            # Train only classical models
            logger.info("Training classical models only...")
            data_results = pipeline._load_and_preprocess_data()
            classical_results = pipeline._train_classical_models()
            pipeline.results = {
                'data': data_results,
                'classical_training': classical_results
            }
        elif args.deep_only:
            # Train only deep learning models
            logger.info("Training deep learning models only...")
            data_results = pipeline._load_and_preprocess_data()
            deep_results = pipeline._train_deep_models()
            pipeline.results = {
                'data': data_results,
                'deep_training': deep_results
            }
        else:
            # Run full pipeline
            pipeline.run_full_pipeline(skip_training=args.skip_training)
        
        # Print summary
        pipeline.print_summary()
        
        logger.info("Pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
