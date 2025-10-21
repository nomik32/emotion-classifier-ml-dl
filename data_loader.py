import logging
import os
import pickle
from typing import Tuple, Dict, Any
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmotionDataLoader:
    """
    Handles loading and preprocessing of the emotion dataset.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the data loader with configuration.
        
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
        
        # Create directories if they don't exist
        os.makedirs(self.config['paths']['processed_dir'], exist_ok=True)
        
    def load_dataset(self) -> Dict[str, pd.DataFrame]:
        """
        Load the emotion dataset from Hugging Face.
        
        Returns:
            Dictionary containing train and test DataFrames
        """
        logger.info("Loading emotion dataset from Hugging Face...")
        
        try:
            # Load the dataset
            dataset = load_dataset("dair-ai/emotion")
            
            # Convert to pandas DataFrames
            train_df = dataset['train'].to_pandas()
            test_df = dataset['test'].to_pandas()
            
            logger.info(f"Loaded {len(train_df)} training samples and {len(test_df)} test samples")
            
            # Add emotion names for easier interpretation
            train_df['emotion'] = train_df['label'].map(self.emotion_labels)
            test_df['emotion'] = test_df['label'].map(self.emotion_labels)
            
            return {
                'train': train_df,
                'test': test_df
            }
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("Splitting data into train/validation/test sets...")
        
        # First split: separate test set
        train_val_df, test_df = train_test_split(
            df,
            test_size=self.config['test_size'],
            random_state=self.config['random_seed'],
            stratify=df['label']
        )
        
        # Second split: separate validation set from train
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=self.config['validation_size'],
            random_state=self.config['random_seed'],
            stratify=train_val_df['label']
        )
        
        logger.info(f"Data split: {len(train_df)} train, {len(val_df)} validation, {len(test_df)} test")
        
        return train_df, val_df, test_df
    
    def save_processed_data(self, data_dict: Dict[str, pd.DataFrame], filename: str = "processed_data.pkl"):
        """
        Save processed data to pickle file.
        
        Args:
            data_dict: Dictionary containing processed DataFrames
            filename: Name of the file to save
        """
        filepath = os.path.join(self.config['paths']['processed_dir'], filename)
        
        with open(filepath, 'wb') as f:
            pickle.dump(data_dict, f)
        
        logger.info(f"Processed data saved to {filepath}")
    
    def load_processed_data(self, filename: str = "processed_data.pkl") -> Dict[str, pd.DataFrame]:
        """
        Load processed data from pickle file.
        
        Args:
            filename: Name of the file to load
            
        Returns:
            Dictionary containing processed DataFrames
        """
        filepath = os.path.join(self.config['paths']['processed_dir'], filename)
        
        if not os.path.exists(filepath):
            logger.warning(f"Processed data file {filepath} not found. Loading from source...")
            return self.load_dataset()
        
        with open(filepath, 'rb') as f:
            data_dict = pickle.load(f)
        
        logger.info(f"Processed data loaded from {filepath}")
        return data_dict
    
    def get_data_statistics(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Get statistics about the dataset.
        
        Args:
            data_dict: Dictionary containing DataFrames
            
        Returns:
            Dictionary with dataset statistics
        """
        stats = {}
        
        for split_name, df in data_dict.items():
            stats[split_name] = {
                'total_samples': len(df),
                'label_distribution': df['label'].value_counts().to_dict(),
                'emotion_distribution': df['emotion'].value_counts().to_dict(),
                'avg_text_length': df['text'].str.len().mean(),
                'max_text_length': df['text'].str.len().max(),
                'min_text_length': df['text'].str.len().min()
            }
        
        return stats
    
    def print_data_info(self, data_dict: Dict[str, pd.DataFrame]):
        """
        Print information about the dataset.
        
        Args:
            data_dict: Dictionary containing DataFrames
        """
        stats = self.get_data_statistics(data_dict)
        
        print("\n" + "="*50)
        print("DATASET INFORMATION")
        print("="*50)
        
        for split_name, split_stats in stats.items():
            print(f"\n{split_name.upper()} SET:")
            print(f"  Total samples: {split_stats['total_samples']}")
            print(f"  Average text length: {split_stats['avg_text_length']:.1f} characters")
            print(f"  Text length range: {split_stats['min_text_length']} - {split_stats['max_text_length']}")
            
            print(f"  Label distribution:")
            for label, count in split_stats['label_distribution'].items():
                emotion = self.emotion_labels[label]
                percentage = (count / split_stats['total_samples']) * 100
                print(f"    {label} ({emotion}): {count} ({percentage:.1f}%)")
        
        print("\n" + "="*50)


def main():
    """Test the data loader functionality."""
    loader = EmotionDataLoader()
    
    # Load dataset
    data_dict = loader.load_dataset()
    
    # Print dataset information
    loader.print_data_info(data_dict)
    
    # Save processed data
    loader.save_processed_data(data_dict)
    
    # Test loading saved data
    loaded_data = loader.load_processed_data()
    
    print(f"\nData loading test completed successfully!")
    print(f"Loaded {len(loaded_data)} splits from processed data.")


if __name__ == "__main__":
    main()
