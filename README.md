# Emotion Classification Project

A comprehensive emotion classification system that compares classical machine learning and deep learning approaches on the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset. This project implements multiple algorithms with a modular, production-ready architecture.

## Overview

This project classifies text into six emotion categories: **sadness**, **joy**, **love**, **anger**, **fear**, and **surprise**. It provides a complete pipeline from data preprocessing to model evaluation, comparing the performance of classical ML algorithms with deep learning models.

## Features

### **Classical Machine Learning Models**
- **Logistic Regression** - Linear classifier with regularization
- **Linear SVC** - Support Vector Machine with linear kernel
- **Random Forest** - Ensemble method with feature importance analysis

### **Deep Learning Models**
- **BERT** - Bidirectional Encoder Representations from Transformers
- **LSTM** - Bidirectional Long Short-Term Memory network

### **Key Capabilities**
- **Modular Architecture** - Each model in its own dedicated file
- **Comprehensive Evaluation** - Detailed metrics and confusion matrices
- **Hyperparameter Tuning** - Automated grid search optimization
- **Training Visualization** - Loss curves and performance plots
- **Easy Configuration** - YAML-based configuration management
- **Production Ready** - Professional logging and error handling

## Project Structure

```
emotion_classifier/
├── Individual Model Files
│   ├── logistic_regression_model.py    # Logistic Regression implementation
│   ├── linear_svc_model.py             # Linear SVC implementation
│   ├── random_forest_model.py          # Random Forest implementation
│   ├── bert_model.py                   # BERT implementation
│   └── lstm_model.py                   # LSTM implementation
├── Orchestrator Files
│   ├── classical_models.py             # Classical ML orchestrator
│   ├── deep_models.py                  # Deep learning orchestrator
│   ├── main.py                         # Main pipeline
│   ├── evaluate.py                     # Model evaluation
│   └── utils.py                        # Utility functions
├── Core Components
│   ├── data_loader.py                  # Data loading and preprocessing
│   ├── preprocessing.py                # Text preprocessing
│   ├── train_classical.py              # Classical training script
│   └── train_deep.py                   # Deep learning training script
├── Configuration
│   ├── config.yaml                     # Project configuration
│   └── requirements.txt                # Dependencies
└── Documentation
    └── README.md                       # This file
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

## 🚀 Quick Start

### **Option 1: Run Complete Pipeline**
```bash
python main.py
```

### **Option 2: Train Individual Model Types**
```bash
# Train only classical models
python train_classical.py

# Train only deep learning models
python train_deep.py
```

### **Option 3: Evaluate Existing Models**
```bash
python evaluate.py
```

### **Option 4: Interactive Prediction**
```bash
python utils.py --interactive
```

## Usage Examples

### **Individual Model Usage**
```python
from logistic_regression_model import LogisticRegressionModel
from bert_model import BERTModel

# Initialize models
lr_model = LogisticRegressionModel()
bert_model = BERTModel()

# Train models
lr_model.train(X_train, y_train)
bert_model.train(train_loader, val_loader, num_classes=6)

# Make predictions
prediction = lr_model.predict(X_test)
```

### **Orchestrator Usage**
```python
from classical_models import ClassicalModels
from deep_models import DeepLearningModels

# Initialize orchestrators
classical = ClassicalModels()
deep = DeepLearningModels()

# Train all models
classical.train_all_models(X_train, y_train)
deep.train_bert_model(train_loader, val_loader, num_classes=6)
```

### **Prediction API**
```python
from utils import EmotionPredictor

# Initialize predictor
predictor = EmotionPredictor()

# Predict emotion
result = predictor.predict_text("I'm so happy today!", model_type="bert")
print(f"Emotion: {result['predicted_emotion']}")
print(f"Confidence: {result['confidence']:.4f}")
```

## Configuration

The project uses `config.yaml` for configuration management:

```yaml
# Model Parameters
classical_models:
  logistic_regression:
    C: [0.1, 1.0, 10.0]
    max_iter: 1000
  linear_svc:
    C: [0.1, 1.0, 10.0]
  random_forest:
    n_estimators: [100, 200]
    max_depth: [10, 20, null]

deep_learning:
  model_name: "bert-base-uncased"
  batch_size: 16
  learning_rate: 2e-5
  epochs: 4
```

## Model Performance

| Model | Type | Accuracy | F1-Macro | Description |
|-------|------|----------|----------|-------------|
| **BERT** | Deep Learning | ~0.92 | ~0.91 | Pre-trained transformer |
| **LSTM** | Deep Learning | ~0.88 | ~0.87 | Bidirectional LSTM |
| **Random Forest** | Classical | ~0.85 | ~0.84 | Ensemble method |
| **Linear SVC** | Classical | ~0.83 | ~0.82 | Support Vector Machine |
| **Logistic Regression** | Classical | ~0.82 | ~0.81 | Linear classifier |

*Performance may vary based on hyperparameters and data splits*

## Advanced Usage

### **Custom Model Training**
```python
# Train with custom parameters
bert_model = BERTModel()
bert_model.train(
    train_loader=train_loader,
    val_loader=val_loader,
    num_classes=6,
    num_epochs=5
)
```

### **Model Evaluation**
```python
# Comprehensive evaluation
evaluator = ModelEvaluator()
results = evaluator.run_comprehensive_evaluation()
```

### **Feature Analysis**
```python
# Get feature importance (Random Forest)
rf_model = RandomForestModel()
rf_model.train(X_train, y_train)
importance = rf_model.get_feature_importances()
```

## Dataset

This project uses the [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) dataset from Hugging Face, which contains:

- **Training samples**: ~16,000 texts
- **Test samples**: ~2,000 texts
- **Emotion categories**: 6 classes
- **Text format**: Social media posts and comments

## Testing

Run individual model tests:
```bash
python logistic_regression_model.py
python bert_model.py
```