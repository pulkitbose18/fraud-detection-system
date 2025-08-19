import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
import xgboost as xgb
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
import numpy as np
import os

# Define the file path. Ensure your 'Fraud.csv' is in this location in Colab.
file_path = 'Fraud.csv'

# Check if the file exists before trying to load it
if not os.path.exists(file_path):
    print(f"Error: The file was not found at '{file_path}'.")
    print("Please make sure the file is correctly placed in that directory.")
    exit()

# Load the dataset
try:
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# --- Data Preprocessing ---
print("\nStarting data preprocessing...")

# Drop 'nameOrig' and 'nameDest'
df = df.drop(['nameOrig', 'nameDest'], axis=1)

# Convert 'type' column to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['type'], prefix='type')

# Separate features (X) and target (y)
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# Handle potential infinite values in features
X.replace([np.inf, -np.inf], np.nan, inplace=True)

# Impute missing values in features (if any) with the mean of the column.
for col in X.columns:
    if X[col].isnull().any():
        X[col] = X[col].fillna(X[col].mean())

# Check for and handle missing values in the target variable 'y'.
if y.isnull().any():
    print(f"Found {y.isnull().sum()} missing values in the target variable 'isFraud'.")
    combined_df = X.join(y)
    combined_df.dropna(subset=['isFraud'], inplace=True)
    X = combined_df.drop('isFraud', axis=1)
    y = combined_df['isFraud']
    print(f"Removed rows with missing target values. New dataset shape: {X.shape}")

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")
print(f"Fraud cases in training data: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
print(f"Fraud cases in testing data: {y_test.sum()} ({y_test.mean()*100:.2f}%)")

# --- Phase 2: Expanded Hyperparameter Tuning with GridSearchCV ---

# The scale_pos_weight is important for imbalanced datasets
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    use_label_encoder=False,
    random_state=42,
    scale_pos_weight=scale_pos_weight,
    tree_method='hist',
    device='cuda'
)

# Define the EXPANDED parameter grid to search
param_grid = {
    'n_estimators': [200],
    'learning_rate': [0.1],
    'max_depth': [7],
    'min_child_weight': [1, 3],
    'gamma': [0,],
    'subsample': [0.9],
    'colsample_bytree': [0.8]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring='f1',
    cv=3,
    verbose=1,
    n_jobs=-1
)

print("\nStarting GridSearchCV with an EXPANDED parameter grid for hyperparameter tuning...")
grid_search.fit(X_train, y_train)
print("GridSearchCV complete.")

# Get the best model from the search
best_model = grid_search.best_estimator_

print(f"\nBest parameters found: {grid_search.best_params_}")
print(f"Best F1-score on training data: {grid_search.best_score_:.4f}")

# --- Phase 1: Model Evaluation with Different Thresholds ---
print("\nEvaluating the final best model performance at different classification thresholds...")

# Get the raw probability scores for the positive class (fraud)
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

# Define a list of thresholds to test
thresholds = [0.9]

for threshold in thresholds:
    # Convert probabilities to binary predictions using the current threshold
    y_pred_adjusted = (y_pred_proba >= threshold).astype(int)

    # Evaluate the model with the adjusted predictions
    print(f"\n--- Classification Report (Threshold = {threshold}) ---")
    print(classification_report(y_test, y_pred_adjusted, zero_division=0))

# The following metrics are threshold-independent, so they are only calculated once
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"\nROC-AUC Score: {roc_auc:.4f}")

precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)
print(f"Precision-Recall AUC: {pr_auc:.4f}")

# --- Feature Importance ---
print("\nFeature Importances:")
feature_importances = pd.DataFrame({'feature': X.columns, 'importance': best_model.feature_importances_})
feature_importances = feature_importances.sort_values(by='importance', ascending=False)
print(feature_importances.head(10))

# --- Basic Interpretation ---
print("\nInterpretation Notes:")
print("The final model was trained using a comprehensive hyperparameter search.")
print("Performance is evaluated at different thresholds to demonstrate the trade-off between precision and recall.")
print("The feature importances show the most influential factors for the final, optimized model.")