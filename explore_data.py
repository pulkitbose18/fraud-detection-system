
import pandas as pd

try:
    df = pd.read_csv("D:\\proggramming\\proggramming\\urgent task\\Fraud.csv")

    print("First 5 rows of the dataset:")
    print(df.head())

    print("\nDataset Info:")
    df.info()

    print("\nDataset Description:")
    print(df.describe())

    print("\nMissing values per column:")
    print(df.isnull().sum())

    print("\nDistribution of 'isFraud' column:")
    print(df['isFraud'].value_counts())

except Exception as e:
    print(f"An error occurred: {e}")
