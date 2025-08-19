# 🔍 Advanced Fraud Detection System

[![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)](https://www.python.org/downloads/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.0.4-orange.svg)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/sklearn-1.6.1-red.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A comprehensive machine learning solution for detecting fraudulent financial transactions using advanced feature engineering and XGBoost classification.

## 🎯 Overview

This project implements a state-of-the-art fraud detection system that analyzes financial transaction patterns to identify potentially fraudulent activities. The system achieves high performance through innovative feature engineering, including the breakthrough `is_exact_drain` feature derived from extensive error analysis.

### Key Features

- **High-Performance ML Model**: XGBoost classifier optimized for fraud detection
- **Advanced Feature Engineering**: Custom features including balance differentials and transaction ratios
- **GPU Acceleration**: CUDA-enabled training for faster model development
- **Comprehensive Analysis**: Multiple model iterations with thorough evaluation
- **Production-Ready**: Serialized model artifacts for deployment

## 📊 Dataset Information

The project uses a synthetic financial dataset simulating mobile money transactions with the following characteristics:

- **Size**: ~6.3M transactions over 30 days (744 time steps)
- **Features**: Transaction type, amount, balances, customer IDs
- **Target**: Binary fraud classification
- **Transaction Types**: CASH-IN, CASH-OUT, DEBIT, PAYMENT, TRANSFER

### Data Dictionary

| Column | Description |
|--------|-------------|
| `step` | Unit of time (1 step = 1 hour) |
| `type` | Transaction type (CASH-IN, CASH-OUT, DEBIT, PAYMENT, TRANSFER) |
| `amount` | Transaction amount in local currency |
| `nameOrig` | Customer initiating the transaction |
| `oldbalanceOrg` | Initial balance before transaction |
| `newbalanceOrig` | New balance after transaction |
| `nameDest` | Transaction recipient |
| `oldbalanceDest` | Recipient's initial balance |
| `newbalanceDest` | Recipient's new balance |
| `isFraud` | Target variable (1 = fraud, 0 = legitimate) |
| `isFlaggedFraud` | System flag for transfers > 200,000 |

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, for GPU acceleration)
- 8GB+ RAM recommended

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/fraud-detection-system.git
   cd fraud-detection-system
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download dataset**
   - Download the fraud detection dataset (`Fraud.csv`) from [here](https://www.kaggle.com/datasets/ealaxi/paysim1) or other sources
   - Place `Fraud.csv` in the root directory
   - Dataset should be ~490MB in size (not included in repository due to GitHub size limits)

### Usage

#### Training the Model

```bash
python final_script_formatted.py
```

This will:
- Load and preprocess the dataset
- Apply feature engineering
- Train the XGBoost model
- Evaluate performance
- Save the trained model as `final_fraud_detection_model.joblib`

#### Loading Pre-trained Model

```python
import joblib
import pandas as pd

# Load the trained model
model = joblib.load('final_fraud_detection_model.joblib')

# Make predictions on new data
predictions = model.predict(X_new)
```

## 🔧 Model Architecture

### Feature Engineering Pipeline

The system employs sophisticated feature engineering techniques:

1. **Balance Differentials**
   ```python
   balance_diff_orig = oldbalanceOrg - newbalanceOrig
   balance_diff_dest = oldbalanceDest - newbalanceDest
   ```

2. **Transaction Ratios**
   ```python
   amount_to_oldbalance_orig_ratio = amount / (oldbalanceOrg + 1e-7)
   ```

3. **Binary Indicators**
   ```python
   is_zero_balance_orig = (oldbalanceOrg == 0).astype(int)
   ```

4. **Breakthrough Feature** 🎯
   ```python
   is_exact_drain = (amount == oldbalanceOrg).astype(int)
   ```

### Model Configuration

```python
XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    n_estimators=200,
    learning_rate=0.1,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=auto_calculated,
    tree_method='hist',
    device='cuda'  # GPU acceleration
)
```

## 📈 Performance Metrics

The final model demonstrates excellent performance on fraud detection:

- **High Precision**: Minimizes false positives
- **Strong Recall**: Effectively catches fraudulent transactions
- **Balanced F1-Score**: Optimal trade-off between precision and recall
- **AUC-ROC**: Superior discrimination capability

*Detailed metrics available in `final_script_output.txt`*

## 📁 Project Structure

```
fraud-detection-system/
├── 📄 README.md                              # Project documentation
├── 📄 requirements.txt                       # Python dependencies
├── 📄 Data Dictionary.txt                    # Dataset field descriptions
├── 📊 Fraud.csv                             # Main dataset (490MB)
├── 🔧 Core Scripts
│   ├── final_script_formatted.py            # Main training script
│   ├── final_script_formatted.ipynb         # Jupyter notebook version
│   ├── fraud_detection_model.py             # Base model implementation
│   └── fraud_detection_model_phase_*.py     # Development phases
├── 🎯 Model Artifacts
│   ├── final_fraud_detection_model.joblib   # Final trained model
│   ├── fraud_detection_model.joblib         # Base model
│   └── fraud_detection_model_smote.joblib   # SMOTE-enhanced model
├── 📊 Analysis & Results
│   ├── final_script_output.txt              # Model performance results
│   ├── analysis_output.txt                  # Detailed analysis
│   ├── false_positives.csv                  # FP analysis
│   ├── false_negatives.csv                  # FN analysis
│   └── evaluate_thresholds_output.txt       # Threshold optimization
├── 🔬 Experimental Scripts
│   ├── fraud_detection_model_gpu_gridsearch.py
│   ├── fraud_dectection_mode_randomizedsearch.py
│   └── evaluate_thresholds.py
└── 📋 Documentation
    └── Task Details.pdf                      # Project requirements
```

## 🛠️ Advanced Features

### GPU Acceleration
The system supports CUDA-enabled GPU training for faster model development:
```python
tree_method='hist',
device='cuda'
```

### Hyperparameter Optimization
Multiple optimization strategies implemented:
- **Grid Search**: Exhaustive parameter exploration
- **Randomized Search**: Efficient parameter sampling
- **Manual Tuning**: Domain-expertise guided optimization

### Class Imbalance Handling
- **Scale Positive Weight**: Automatic class weight balancing
- **SMOTE Integration**: Synthetic minority oversampling (experimental)
- **Stratified Sampling**: Maintains class distribution in train/test splits

## 📊 Model Evaluation

### Threshold Analysis
The project includes comprehensive threshold evaluation to optimize the precision-recall trade-off:

```bash
python evaluate_thresholds.py
```

### Error Analysis
Detailed analysis of model errors to drive feature engineering:
- False positive patterns identification
- False negative case studies
- Feature importance analysis

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Setup

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- XGBoost team for the excellent gradient boosting framework
- scikit-learn community for comprehensive ML tools
- Financial data simulation methodology inspired by industry best practices

## 📧 Contact

Project Link: [https://github.com/yourusername/fraud-detection-system](https://github.com/yourusername/fraud-detection-system)

---

**Note**: This project is for educational and research purposes. For production fraud detection systems, additional security measures, real-time processing capabilities, and regulatory compliance considerations should be implemented.
