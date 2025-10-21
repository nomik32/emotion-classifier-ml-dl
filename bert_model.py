import logging
import os
import pickle
from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModel, AutoConfig,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.metrics import f1_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmotionDataset(Dataset):
    """
    PyTorch Dataset for emotion classification.
    """
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 128):
        """
        Initialize the dataset.
        
        Args:
            texts: List of text strings
            labels: List of labels
            tokenizer: Hugging Face tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class EmotionBERT(nn.Module):
    """
    BERT model for emotion classification.
    """
    
    def __init__(self, model_name: str, num_classes: int, dropout_rate: float = 0.1):
        """
        Initialize the BERT model.
        
        Args:
            model_name: Name of the pre-trained BERT model
            num_classes: Number of emotion classes
            dropout_rate: Dropout rate
        """
        super(EmotionBERT, self).__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask, labels=None):
        """
        Forward pass through the model.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Ground truth labels (optional)
            
        Returns:
            Model outputs
        """
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
        
        return {
            'loss': loss,
            'logits': logits
        }


class BERTModel:
    """
    Dedicated BERT model for emotion classification.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize the BERT model handler.
        
        Args:
            config_path: Path to the configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.tokenizer = None
        self.best_score = 0
        self.trained = False
        self.training_history = {
            'train_losses': [],
            'val_losses': [],
            'val_f1_scores': []
        }
        
        # Create models directory
        os.makedirs(self.config['paths']['models_dir'], exist_ok=True)
    
    def initialize_model(self, num_classes: int) -> EmotionBERT:
        """
        Initialize BERT model.
        
        Args:
            num_classes: Number of emotion classes
            
        Returns:
            Initialized BERT model
        """
        model_name = self.config['deep_learning']['model_name']
        dropout_rate = self.config['deep_learning']['dropout_rate']
        
        self.model = EmotionBERT(model_name, num_classes, dropout_rate)
        logger.info(f"Initialized BERT model: {model_name}")
        
        return self.model
    
    def initialize_tokenizer(self):
        """
        Initialize BERT tokenizer.
        """
        model_name = self.config['deep_learning']['model_name']
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        logger.info(f"Initialized BERT tokenizer: {model_name}")
    
    def create_data_loaders(self, processed_data: Dict[str, Any], batch_size: int = None) -> Dict[str, DataLoader]:
        """
        Create PyTorch DataLoaders for training and validation.
        
        Args:
            processed_data: Dictionary containing processed data
            batch_size: Batch size (if None, uses config)
            
        Returns:
            Dictionary containing DataLoaders
        """
        if batch_size is None:
            batch_size = self.config['deep_learning']['batch_size']
        
        if self.tokenizer is None:
            self.initialize_tokenizer()
        
        data_loaders = {}
        
        for split_name, data in processed_data.items():
            if split_name in ['train', 'validation']:
                texts = data['texts']
                labels = data['labels']
                
                dataset = EmotionDataset(
                    texts=texts,
                    labels=labels,
                    tokenizer=self.tokenizer,
                    max_length=self.config['max_seq_length']
                )
                
                data_loaders[split_name] = DataLoader(
                    dataset,
                    batch_size=batch_size,
                    shuffle=(split_name == 'train'),
                    num_workers=0
                )
        
        logger.info(f"Created DataLoaders with batch size: {batch_size}")
        return data_loaders
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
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
        if num_epochs is None:
            num_epochs = self.config['deep_learning']['epochs']
        
        logger.info("Training BERT model...")
        
        # Initialize model
        if self.model is None:
            self.initialize_model(num_classes)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        # Initialize optimizer and scheduler
        optimizer = AdamW(
            self.model.parameters(),
            lr=self.config['deep_learning']['learning_rate'],
            weight_decay=self.config['deep_learning']['weight_decay']
        )
        
        total_steps = len(train_loader) * num_epochs
        warmup_steps = self.config['deep_learning']['warmup_steps']
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training history
        train_losses = []
        val_losses = []
        val_f1_scores = []
        
        best_val_f1 = 0
        best_model_state = None
        
        for epoch in range(num_epochs):
            logger.info(f"Epoch {epoch + 1}/{num_epochs}")
            
            # Training phase
            self.model.train()
            train_loss = 0
            
            for batch in tqdm(train_loader, desc="Training"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                optimizer.zero_grad()
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs['loss']
                
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                train_loss += loss.item()
            
            avg_train_loss = train_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # Validation phase
            self.model.eval()
            val_loss = 0
            val_predictions = []
            val_labels = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['labels'].to(device)
                    
                    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    loss = outputs['loss']
                    
                    val_loss += loss.item()
                    
                    predictions = torch.argmax(outputs['logits'], dim=1)
                    val_predictions.extend(predictions.cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())
            
            avg_val_loss = val_loss / len(val_loader)
            val_losses.append(avg_val_loss)
            
            val_f1 = f1_score(val_labels, val_predictions, average='macro')
            val_f1_scores.append(val_f1)
            
            logger.info(f"Epoch {epoch + 1}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val F1: {val_f1:.4f}")
            
            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_model_state = self.model.state_dict().copy()
        
        # Load best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        # Store training history
        self.training_history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_f1_scores': val_f1_scores
        }
        
        self.best_score = best_val_f1
        self.trained = True
        
        logger.info(f"BERT training completed. Best validation F1: {best_val_f1:.4f}")
        
        return {
            'model_name': 'bert',
            'best_val_f1': best_val_f1,
            'training_history': self.training_history
        }
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """
        Evaluate the model on test data.
        
        Args:
            test_loader: Test DataLoader
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(device)
        
        self.model.eval()
        test_predictions = []
        test_labels = []
        test_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Testing"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                
                if outputs['loss'] is not None:
                    test_loss += outputs['loss'].item()
                
                predictions = torch.argmax(outputs['logits'], dim=1)
                test_predictions.extend(predictions.cpu().numpy())
                test_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, test_predictions)
        f1_macro = f1_score(test_labels, test_predictions, average='macro')
        f1_weighted = f1_score(test_labels, test_predictions, average='weighted')
        
        results = {
            'model_name': 'bert',
            'accuracy': accuracy,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'test_loss': test_loss / len(test_loader),
            'predictions': test_predictions,
            'true_labels': test_labels
        }
        
        logger.info(f"BERT evaluation completed. Accuracy: {accuracy:.4f}, F1-macro: {f1_macro:.4f}")
        return results
    
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Make prediction for a single text.
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary containing prediction results
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        if self.tokenizer is None:
            self.initialize_tokenizer()
        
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
        self.model.to(device)
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Make prediction
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(logits, dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probabilities[0].cpu().numpy()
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
            filepath = os.path.join(self.config['paths']['models_dir'], 'bert_best.pt')
        
        torch.save(self.model.state_dict(), filepath)
        logger.info(f"BERT model saved to {filepath}")
        
        # Save tokenizer
        if self.tokenizer is not None:
            tokenizer_path = os.path.join(self.config['paths']['models_dir'], 'bert_tokenizer')
            self.tokenizer.save_pretrained(tokenizer_path)
            logger.info(f"BERT tokenizer saved to {tokenizer_path}")
    
    def load_model(self, filepath: str = None):
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to load the model from (if None, uses default)
        """
        if filepath is None:
            filepath = os.path.join(self.config['paths']['models_dir'], 'bert_best.pt')
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Load tokenizer first
        tokenizer_path = os.path.join(self.config['paths']['models_dir'], 'bert_tokenizer')
        if os.path.exists(tokenizer_path):
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            logger.info(f"BERT tokenizer loaded from {tokenizer_path}")
        
        # Load model state dict
        state_dict = torch.load(filepath, map_location='cpu')
        
        # Initialize model with correct number of classes (assuming 6 emotions)
        if self.model is None:
            self.initialize_model(6)
        
        self.model.load_state_dict(state_dict)
        self.trained = True
        logger.info(f"BERT model loaded from {filepath}")
    
    def plot_training_history(self, save_path: str = None):
        """
        Plot training history.
        
        Args:
            save_path: Path to save the plot (optional)
        """
        if not self.trained:
            raise ValueError("Model has not been trained yet")
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot losses
        axes[0].plot(self.training_history['train_losses'], label='Training Loss')
        axes[0].plot(self.training_history['val_losses'], label='Validation Loss')
        axes[0].set_title('BERT Training History - Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot F1 scores
        axes[1].plot(self.training_history['val_f1_scores'], label='Validation F1', color='green')
        axes[1].set_title('BERT Training History - F1 Score')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('F1 Score')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")
        
        plt.show()
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            'model_name': 'bert',
            'model_type': 'deep_learning',
            'trained': self.trained,
            'best_score': self.best_score,
            'algorithm': 'BERT (Bidirectional Encoder Representations from Transformers)',
            'description': 'Pre-trained transformer model fine-tuned for emotion classification'
        }


def main():
    """Test the BERT model functionality."""
    from data_loader import EmotionDataLoader
    from preprocessing import TextPreprocessor
    
    # Load and preprocess data
    loader = EmotionDataLoader()
    data_dict = loader.load_dataset()
    
    preprocessor = TextPreprocessor()
    processed_data = preprocessor.preprocess_data(data_dict)
    
    # Initialize BERT model
    bert_model = BERTModel()
    
    # Create data loaders
    data_loaders = bert_model.create_data_loaders(processed_data)
    
    # Get number of classes
    num_classes = len(set(processed_data['train']['labels']))
    
    # Train model
    training_results = bert_model.train(
        data_loaders['train'],
        data_loaders['validation'],
        num_classes
    )
    
    print(f"\nBERT Training Results:")
    print(f"  Best Validation F1: {training_results['best_val_f1']:.4f}")
    
    # Save model
    bert_model.save_model()
    
    print(f"\nBERT model test completed successfully!")


if __name__ == "__main__":
    main()
