import pandas as pd

file_path = "data/cleaned/credit_score_cleaned.csv"

df = pd.read_csv(file_path, low_memory=False)

print("=" * 60)
print("CREDIT SCORE DATASET INTEGRITY CHECK")
print("=" * 60)

print("\n1. Dataset shape:")
print(df.shape)

print("\n2. Column names:")
for column in df.columns:
    print(repr(column))

print("\n3. Sample values from potentially affected columns:")

check_columns = [
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Credit_Mix",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Credit_History_Age",
]

for column in check_columns:
    if column in df.columns:
        print(f"\n{column}:")
        print(df[column].head(10).to_list())

print("\n4. Numeric conversion check:")

numeric_columns = [
    "Age",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
]

for column in numeric_columns:
    if column in df.columns:
        converted = pd.to_numeric(df[column], errors="coerce")

        invalid = df[column].notna() & converted.isna()

        print(
            f"{column}: "
            f"invalid non-missing values = {invalid.sum()}"
        )

        if invalid.any():
            print("Examples:", df.loc[invalid, column].head(5).to_list())

print("\n5. Credit score labels:")
print(df["Credit_Score"].value_counts(dropna=False))

print("\n6. Duplicate rows:")
print(df.duplicated().sum())

print("\n7. Integrity check completed.")