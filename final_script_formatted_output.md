# Final Fraud Detection Model
This notebook trains our final, optimized model based on all previous experiments and analysis. The key feature, `is_exact_drain`, was derived from error analysis.


```python
# Step 1: Import Libraries
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np
import joblib
```

## Step 2: Load the Full Dataset


```python
# Load the full dataset
try:
    df = pd.read_csv("Fraud.csv")
    print("Full dataset loaded successfully.")
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()
```

    Full dataset loaded successfully.
    

## Step 3: Data Preprocessing & Feature Engineering
This section includes all the feature engineering steps we developed, including the final `is_exact_drain` feature.


```python
print("Starting data preprocessing and feature engineering...")
df = df.drop(['nameOrig', 'nameDest'], axis=1)

# Previous features
df['balance_diff_orig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
df['balance_diff_dest'] = df['oldbalanceDest'] - df['newbalanceDest']
df['amount_to_oldbalance_orig_ratio'] = df['amount'] / (df['oldbalanceOrg'] + 1e-7)
df['amount_to_oldbalance_dest_ratio'] = df['amount'] / (df['oldbalanceDest'] + 1e-7)
df['is_zero_balance_orig'] = (df['oldbalanceOrg'] == 0).astype(int)
df['is_zero_balance_dest'] = (df['oldbalanceDest'] == 0).astype(int)

# One-hot encode type
df = pd.get_dummies(df, columns=['type'], prefix='type')
df['is_cashout_and_transfer'] = (df['type_CASH_OUT'] == 1) | (df['type_TRANSFER'] == 1)

# *** NEW FEATURE FROM ERROR ANALYSIS ***
df['is_exact_drain'] = (df['amount'] == df['oldbalanceOrg']).astype(int)
print("New 'is_exact_drain' feature created.")
```

    Starting data preprocessing and feature engineering...
    

    New 'is_exact_drain' feature created.
    

## Step 4: Prepare Data for Modeling
Here we handle any infinite values, impute missing data, and split the data into training and testing sets.


```python
# Prepare data for model
X = df.drop('isFraud', axis=1)
y = df['isFraud']

X.replace([np.inf, -np.inf], np.nan, inplace=True)
for col in X.columns:
    if X[col].isnull().any():
        X[col] = X[col].fillna(X[col].mean())

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Data preparation complete.")
```

    Data preparation complete.
    

## Step 5: Train the Final Champion Model
We instantiate the XGBoost classifier with the best parameters found in our experiments and train it on the full training data.


```python
print("\nTraining the final, optimized model on the full dataset...")
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

champion_model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='auc',
    random_state=42,
    scale_pos_weight=scale_pos_weight,
    tree_method='hist',
    device='cuda',
    # Best parameters from previous runs
    n_estimators=200,
    learning_rate=0.1,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0
)

champion_model.fit(X_train, y_train)
print("Model training complete.")
```

    
    Training the final, optimized model on the full dataset...
    

    Model training complete.
    

## Step 6: Evaluate Model Performance
We'll generate the final classification report to confirm the model's performance on the unseen test data.


```python
print("\nEvaluating final model performance...")
y_pred = champion_model.predict(X_test)
print("\nFinal Classification Report:")
print(classification_report(y_test, y_pred))
```

    
    Evaluating final model performance...
    

    D:\proggramming\proggramming\urgent task\venv\lib\site-packages\xgboost\core.py:729: UserWarning: [13:38:40] WARNING: C:\actions-runner\_work\xgboost\xgboost\src\common\error_msg.cc:58: Falling back to prediction using DMatrix due to mismatched devices. This might lead to higher memory usage and slower performance. XGBoost is running on: cuda:0, while the input data is on: cpu.
    Potential solutions:
    - Use a data structure that matches the device ordinal in the booster.
    - Set the device for booster before call to inplace_predict.
    
    This warning will only be shown once.
    
      return func(**kwargs)
    

    
    Final Classification Report:
                  precision    recall  f1-score   support
    
               0       1.00      1.00      1.00   1270881
               1       1.00      1.00      1.00      1643
    
        accuracy                           1.00   1272524
       macro avg       1.00      1.00      1.00   1272524
    weighted avg       1.00      1.00      1.00   1272524
    
    

## Step 7: Save the Final Model
The trained model object is saved to a file for future use.


```python
joblib.dump(champion_model, 'final_fraud_detection_model.joblib')
print("\nFinal model saved to 'final_fraud_detection_model.joblib'")
```

    
    Final model saved to 'final_fraud_detection_model.joblib'

    
    

## Step 8: Analyze Feature Importance
Let's check the feature importances to confirm that our new `is_exact_drain` feature is as influential as we expect.


```python
print("\nFeature Importances:")
feature_importances = pd.DataFrame({'feature': X.columns, 'importance': champion_model.feature_importances_})
feature_importances_sorted = feature_importances.sort_values(by='importance', ascending=False)
print(feature_importances_sorted.head(10))
```

    
    Feature Importances:
                                feature  importance
    19                   is_exact_drain    0.817115
    7                 balance_diff_orig    0.099567
    17                    type_TRANSFER    0.021108
    3                    newbalanceOrig    0.019631
    9   amount_to_oldbalance_orig_ratio    0.007278
    6                    isFlaggedFraud    0.006620
    14                    type_CASH_OUT    0.005627
    11             is_zero_balance_orig    0.004409
    18          is_cashout_and_transfer    0.003767
    10  amount_to_oldbalance_dest_ratio    0.002839
    
