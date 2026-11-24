
from pathlib import Path
import pandas as pd

data_path = Path("data/raw/train.csv")

df = pd.read_csv(data_path, low_memory=False)

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)

print("Dataset shape:", df.shape)
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nMISSING VALUES:")
print(df.isnull().sum().sort_values(ascending=False))

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nCREDIT SCORE DISTRIBUTION:")
print(df["Credit_Score"].value_counts())

print("\nCREDIT SCORE PERCENTAGES:")
print(
    (df["Credit_Score"].value_counts(normalize=True) * 100)
    .round(2)
)

print("\nUNIQUE CREDIT SCORE VALUES:")
print(df["Credit_Score"].unique())
