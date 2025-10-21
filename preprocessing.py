import logging
import os
import re
import pickle
from typing import List, Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from transformers import AutoTokenizer
import torch
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class TextPreprocessor:
    """
    Handles text preprocessing for emotion classification.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the preprocessor with configuration.
        
        Args:
            config_path: Path to the configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.tfidf_vectorizer = None
        self.label_encoder = LabelEncoder()
        self.bert_tokenizer = None
        self.stop_words = set(stopwords.words('english'))
        
        # Create models directory
        os.makedirs(self.config['paths']['models_dir'], exist_ok=True)
    
    def clean_text(self, text: str) -> str:
        """
        Clean text by removing unwanted characters and normalizing.
        
        Args:
            text: Input text string
            
        Returns:
            Cleaned text string
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def tokenize_text(self, text: str, remove_stopwords: bool = False) -> List[str]:
        """
        Tokenize text using NLTK.
        
        Args:
            text: Input text string
            remove_stopwords: Whether to remove stopwords
            
        Returns:
            List of tokens
        """
        # Clean text first
        text = self.clean_text(text)
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords if requested
        if remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        return tokens
    
    def prepare_classical_features(self, texts: List[str]) -> Tuple[np.ndarray, TfidfVectorizer]:
        """
        Prepare TF-IDF features for classical ML models.
        
        Args:
            texts: List of text strings
            
        Returns:
            Tuple of (tfidf_features, vectorizer)
        """
        logger.info("Preparing TF-IDF features for classical models...")
        
        # Initialize TF-IDF vectorizer
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.config['max_features'],
            ngram_range=tuple(self.config['ngram_range']),
            stop_words='english',
            lowercase=True,
            strip_accents='unicode'
        )
        
        # Fit and transform
        tfidf_features = self.tfidf_vectorizer.fit_transform(texts)
        
        logger.info(f"TF-IDF features shape: {tfidf_features.shape}")
        logger.info(f"Vocabulary size: {len(self.tfidf_vectorizer.vocabulary_)}")
        
        return tfidf_features, self.tfidf_vectorizer
    
    def prepare_deep_features(self, texts: List[str], labels: List[int] = None) -> Dict[str, torch.Tensor]:
        """
        Prepare tokenized features for deep learning models.
        
        Args:
            texts: List of text strings
            labels: List of labels (optional)
            
        Returns:
            Dictionary containing tokenized tensors
        """
        logger.info("Preparing tokenized features for deep learning models...")
        
        # Initialize BERT tokenizer
        model_name = self.config['deep_learning']['model_name']
        self.bert_tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Tokenize texts
        tokenized = self.bert_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.config['max_seq_length'],
            return_tensors='pt'
        )
        
        result = {
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask']
        }
        
        # Add labels if provided
        if labels is not None:
            result['labels'] = torch.tensor(labels, dtype=torch.long)
        
        logger.info(f"Tokenized features shape: {result['input_ids'].shape}")
        
        return result
    
    def encode_labels(self, labels: List[str]) -> np.ndarray:
        """
        Encode string labels to integers.
        
        Args:
            labels: List of string labels
            
        Returns:
            Array of encoded labels
        """
        return self.label_encoder.fit_transform(labels)
    
    def decode_labels(self, encoded_labels: np.ndarray) -> List[str]:
        """
        Decode integer labels back to strings.
        
        Args:
            encoded_labels: Array of encoded labels
            
        Returns:
            List of decoded labels
        """
        return self.label_encoder.inverse_transform(encoded_labels)
    
    def save_preprocessors(self):
        """
        Save preprocessors to disk.
        """
        logger.info("Saving preprocessors...")
        
        # Save TF-IDF vectorizer
        if self.tfidf_vectorizer is not None:
            tfidf_path = os.path.join(self.config['paths']['models_dir'], 'tfidf_vectorizer.pkl')
            with open(tfidf_path, 'wb') as f:
                pickle.dump(self.tfidf_vectorizer, f)
            logger.info(f"TF-IDF vectorizer saved to {tfidf_path}")
        
        # Save label encoder
        label_encoder_path = os.path.join(self.config['paths']['models_dir'], 'label_encoder.pkl')
        with open(label_encoder_path, 'wb') as f:
            pickle.dump(self.label_encoder, f)
        logger.info(f"Label encoder saved to {label_encoder_path}")
        
        # Save BERT tokenizer
        if self.bert_tokenizer is not None:
            tokenizer_path = os.path.join(self.config['paths']['models_dir'], 'bert_tokenizer')
            self.bert_tokenizer.save_pretrained(tokenizer_path)
            logger.info(f"BERT tokenizer saved to {tokenizer_path}")
    
    def load_preprocessors(self):
        """
        Load preprocessors from disk.
        """
        logger.info("Loading preprocessors...")
        
        # Load TF-IDF vectorizer
        tfidf_path = os.path.join(self.config['paths']['models_dir'], 'tfidf_vectorizer.pkl')
        if os.path.exists(tfidf_path):
            with open(tfidf_path, 'rb') as f:
                self.tfidf_vectorizer = pickle.load(f)
            logger.info(f"TF-IDF vectorizer loaded from {tfidf_path}")
        
        # Load label encoder
        label_encoder_path = os.path.join(self.config['paths']['models_dir'], 'label_encoder.pkl')
        if os.path.exists(label_encoder_path):
            with open(label_encoder_path, 'rb') as f:
                self.label_encoder = pickle.load(f)
            logger.info(f"Label encoder loaded from {label_encoder_path}")
        
        # Load BERT tokenizer
        tokenizer_path = os.path.join(self.config['paths']['models_dir'], 'bert_tokenizer')
        if os.path.exists(tokenizer_path):
            self.bert_tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            logger.info(f"BERT tokenizer loaded from {tokenizer_path}")
    
    def preprocess_data(self, data_dict: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """
        Preprocess all data splits for both classical and deep learning models.
        
        Args:
            data_dict: Dictionary containing DataFrames
            
        Returns:
            Dictionary containing preprocessed features
        """
        logger.info("Starting data preprocessing...")
        
        processed_data = {}
        
        for split_name, df in data_dict.items():
            logger.info(f"Processing {split_name} split...")
            
            texts = df['text'].tolist()
            labels = df['label'].tolist()
            
            # Prepare classical features
            tfidf_features, _ = self.prepare_classical_features(texts)
            
            # Prepare deep learning features
            deep_features = self.prepare_deep_features(texts, labels)
            
            processed_data[split_name] = {
                'texts': texts,
                'labels': labels,
                'tfidf_features': tfidf_features,
                'deep_features': deep_features
            }
        
        # Save preprocessors
        self.save_preprocessors()
        
        logger.info("Data preprocessing completed!")
        return processed_data
    
    def get_feature_info(self, processed_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get information about the processed features.
        
        Args:
            processed_data: Dictionary containing processed features
            
        Returns:
            Dictionary with feature information
        """
        info = {}
        
        for split_name, data in processed_data.items():
            info[split_name] = {
                'num_samples': len(data['texts']),
                'tfidf_shape': data['tfidf_features'].shape,
                'deep_features_shape': {
                    'input_ids': data['deep_features']['input_ids'].shape,
                    'attention_mask': data['deep_features']['attention_mask'].shape
                },
                'num_classes': len(set(data['labels'])),
                'class_distribution': pd.Series(data['labels']).value_counts().to_dict()
            }
        
        return info


def main():
    """Test the preprocessing functionality."""
    from data_loader import EmotionDataLoader
    
    # Load data
    loader = EmotionDataLoader()
    data_dict = loader.load_dataset()
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Preprocess data
    processed_data = preprocessor.preprocess_data(data_dict)
    
    # Print feature information
    feature_info = preprocessor.get_feature_info(processed_data)
    
    print("\n" + "="*50)
    print("PREPROCESSING RESULTS")
    print("="*50)
    
    for split_name, info in feature_info.items():
        print(f"\n{split_name.upper()} SET:")
        print(f"  Samples: {info['num_samples']}")
        print(f"  TF-IDF shape: {info['tfidf_shape']}")
        print(f"  Deep features shape: {info['deep_features_shape']}")
        print(f"  Classes: {info['num_classes']}")
    
    print(f"\nPreprocessing test completed successfully!")


if __name__ == "__main__":
    main()
