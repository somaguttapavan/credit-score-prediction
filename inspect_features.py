import pandas as pd
from pathlib import Path

data_path = Path("data/raw/train.csv")
df = pd.read_csv(data_path)

print("Dataset columns:")
print(df.columns.tolist())

print("\nCredit_History_Age examples:")
if "Credit_History_Age" in df.columns:
    print(df["Credit_History_Age"].dropna().head(10).to_list())
else:
    print("Column not found")

print("\nType_of_Loan examples:")
if "Type_of_Loan" in df.columns:
    print(df["Type_of_Loan"].dropna().head(10).to_list())
else:
    print("Column not found")