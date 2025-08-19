
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
import numpy as np
import joblib

# Load the dataset
try:
    df = pd.read_csv("Fraud.csv")
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# --- Data Preprocessing ---

# Drop 'nameOrig' and 'nameDest' as they are identifiers and not useful for direct modeling
# unless specific feature engineering is applied (e.g., transaction counts per user).
# For simplicity, we'll drop them for now.
df = df.drop(['nameOrig', 'nameDest'], axis=1)

# --- Feature Engineering ---
df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
df['balance_diff_dest'] = df['oldbalanceDest'] - df['newbalanceDest']

df['amount_to_oldbalance_orig_ratio'] = df['amount'] / (df['oldbalanceOrg'] + 1e-7) # Add small epsilon to avoid division by zero
df['amount_to_oldbalance_dest_ratio'] = df['amount'] / (df['oldbalanceDest'] + 1e-7) # Add small epsilon to avoid division by zero

df['is_zero_balance_orig'] = (df['oldbalanceOrg'] == 0).astype(int)
df['is_zero_balance_dest'] = (df['oldbalanceDest'] == 0).astype(int)

# Convert 'type' column to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['type'], prefix='type')
df['is_cashout_and_transfer'] = (df['type_CASH_OUT'] == 1) | (df['type_TRANSFER'] == 1)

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

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")
print(f"Fraud cases in training data: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
print(f"Fraud cases in testing data: {y_test.sum()} ({y_test.mean()*100:.2f}%)")

# --- XGBoost Model Training (Hyperparameter Tuning with GridSearchCV) ---

# Initialize XGBoost Classifier with initial parameters
# 'scale_pos_weight' is used to handle imbalanced datasets.
# It's calculated as (count(negative_examples) / count(positive_examples)).
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    random_state=42,
    scale_pos_weight=scale_pos_weight, # Handle class imbalance
    tree_method='hist',      # Use GPU for tree construction
    device='cuda'              # Use GPU for prediction
)

# Define the parameter grid to search
param_grid = {
    'n_estimators': [50, 100, 200],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9],
    'gamma': [0, 0.1, 0.2]
}

# Initialize GridSearchCV
grid_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_grid,
    scoring='f1',
    cv=3,  # 3-fold cross-validation
    verbose=1, # Show progress
    n_jobs=1, # Use all available CPU cores
    n_iter=50 # Number of parameter settings that are sampled
)

print("\nStarting GridSearchCV for hyperparameter tuning...")
grid_search.fit(X_train, y_train)
print("GridSearchCV complete.")

# Get the best model
model = grid_search.best_estimator_

print(f"\nBest parameters found: {grid_search.best_params_}")
print(f"Best F1-score on training data: {grid_search.best_score_:.4f}")

# Save the trained model
joblib.dump(model, 'fraud_detection_model.joblib')


# --- Model Evaluation ---

print("\nEvaluating model performance...")
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC Score: {roc_auc:.4f}")

# Precision-Recall Curve and AUC
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
print(f"Precision-Recall AUC: {pr_auc:.4f}")

# --- Feature Importance ---
print("\nFeature Importances:")
feature_importances = pd.DataFrame({'feature': X.columns, 'importance': model.feature_importances_})
feature_importances = feature_importances.sort_values(by='importance', ascending=False)
print(feature_importances.head(10))

# --- Basic Interpretation ---
print("\nInterpretation Notes:")
print("The 'isFraud' column is highly imbalanced, which is typical for fraud detection datasets.")
print("The `scale_pos_weight` parameter in XGBoost helps to address this imbalance.")
print("ROC-AUC and Precision-Recall AUC are important metrics for imbalanced datasets.")
print("High precision means fewer false positives (predicting fraud when it's not).")
print("High recall means fewer false negatives (missing actual fraud).")
print("The feature importances indicate which features the model found most useful for prediction.")
print("Further steps would involve hyperparameter tuning, cross-validation, and more advanced feature engineering.")
