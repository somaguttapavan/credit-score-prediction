import pandas as pd

file_path = "data/cleaned/credit_score_cleaned.csv"

df = pd.read_csv(file_path, low_memory=False)

print("Dataset shape:", df.shape)

print("\nData types:")
print(df.dtypes.to_string())

print("\nMissing values:")
print(df.isnull().sum().to_string())

print("\nCredit score distribution:")
print(df["Credit_Score"].value_counts(dropna=False))

print("\nFirst 5 rows (sensitive identifiers excluded):")

sensitive_columns = ["Name", "SSN", "ID", "Customer_ID"]
safe_columns = [c for c in df.columns if c not in sensitive_columns]

print(df[safe_columns].head().to_string(index=False))