import pandas as pd
import warnings

# Suppress pandas warnings for cleaner output
warnings.simplefilter(action='ignore', category=FutureWarning)

try:
    fn_df = pd.read_csv("false_negatives.csv")
    fp_df = pd.read_csv("false_positives.csv")
except FileNotFoundError:
    print("Please make sure 'false_negatives.csv' and 'false_positives.csv' are in the same directory as this script.")
    exit()

print("--- Analysis of False Negatives (Fraud the Model Missed) ---")
print(f"Number of missed fraud cases: {len(fn_df)}")
fn_types = fn_df[['type_CASH_OUT', 'type_TRANSFER']].sum()
print("\nTransaction types for missed fraud:")
print(fn_types)
print("\nKey stats for missed fraud (False Negatives):")
print(fn_df[['amount', 'oldbalanceOrg', 'newbalanceOrig', 'balance_diff_orig', 'amount_to_oldbalance_orig_ratio']].describe())

print("\n" + "="*60 + "\n")

print("--- Analysis of False Positives (Legitimate Transactions Flagged as Fraud) ---")
print(f"Number of wrongly flagged cases: {len(fp_df)}")
fp_types = fp_df[['type_CASH_OUT', 'type_TRANSFER']].sum()
print("\nTransaction types for wrongly flagged transactions:")
print(fp_types)
print("\nKey stats for wrongly flagged transactions (False Positives):")
print(fp_df[['amount', 'oldbalanceOrg', 'newbalanceOrig', 'balance_diff_orig', 'amount_to_oldbalance_orig_ratio']].describe())