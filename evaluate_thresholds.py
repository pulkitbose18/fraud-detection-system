import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
import numpy as np
import joblib

# Load the dataset
try:
    df = pd.read_csv("D:\\proggramming\\proggramming\\urgent task\\Fraud.csv")
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# --- Data Preprocessing ---

# Drop 'nameOrig' and 'nameDest' as they are identifiers and not useful for direct modeling
# unless specific feature engineering is applied (e.g., transaction counts per user).
# For simplicity, we'll drop them for now.
df = df.drop(['nameOrig', 'nameDest'], axis=1)

# Convert 'type' column to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['type'], prefix='type')

# Separate features (X) and target (y)
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# Handle potential infinite values that might arise from division by zero in feature engineering
# or other operations. Replace them with NaN and then impute.
X.replace([np.inf, -np.inf], np.nan, inplace=True)

# Impute missing values (if any) with the mean of the column.
# This is a simple imputation strategy. More sophisticated methods might be needed for real-world data.
for col in X.columns:
    if X[col].isnull().any():
        X[col] = X[col].fillna(X[col].mean())

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Load the trained model
try:
    model = joblib.load('fraud_detection_model.joblib')
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

print("\nEvaluating model performance at different thresholds...")

y_pred_proba = model.predict_proba(X_test)[:, 1]

thresholds = np.arange(0.1, 1.0, 0.1)

for threshold in thresholds:
    y_pred_threshold = (y_pred_proba >= threshold).astype(int)
    report = classification_report(y_test, y_pred_threshold, output_dict=True)
    
    precision_fraud = report['1']['precision']
    recall_fraud = report['1']['recall']
    f1_score_fraud = report['1']['f1-score']
    
    print(f"\n--- Threshold: {threshold:.1f} ---")
    print(f"Precision (Fraud): {precision_fraud:.4f}")
    print(f"Recall (Fraud): {recall_fraud:.4f}")
    print(f"F1-Score (Fraud): {f1_score_fraud:.4f}")
