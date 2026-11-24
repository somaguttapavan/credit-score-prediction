
from pathlib import Path
import warnings

import joblib
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS = BASE_DIR / "artifacts"
DATA_PATH = BASE_DIR / "data" / "cleaned" / "credit_score_cleaned.csv"

# --------------------------------------------------
# 1. Load existing artifacts
# --------------------------------------------------
model = joblib.load(ARTIFACTS / "credit_score_random_forest.pkl")
preprocessor = joblib.load(ARTIFACTS / "credit_score_preprocessor.pkl")
label_encoder = joblib.load(ARTIFACTS / "credit_score_label_encoder.pkl")

print("=" * 65)
print("MODEL DIAGNOSTICS")
print("=" * 65)

# --------------------------------------------------
# 2. Global model feature importance
# --------------------------------------------------
print("\n[1] TOP MODEL FEATURES")

if hasattr(model, "feature_importances_"):
    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        feature_names = [
            f"transformed_feature_{i}"
            for i in range(len(model.feature_importances_))
        ]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    print(importance_df.head(15).to_string(index=False))
    importance_df.to_csv(
        BASE_DIR / "model_feature_importance.csv",
        index=False,
    )
    print("\nSaved: model_feature_importance.csv")
else:
    print("This model does not expose feature_importances_.")

# --------------------------------------------------
# 3. Dataset analytics
# --------------------------------------------------
print("\n[2] CLEANED DATASET SUMMARY")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Duplicate rows:", int(df.duplicated().sum()))

if "Credit_Score" not in df.columns:
    raise ValueError("Credit_Score target column was not found.")

print("\nCredit-score distribution:")
counts = df["Credit_Score"].value_counts(dropna=False)
distribution = pd.DataFrame({
    "Count": counts,
    "Percentage": (counts / len(df) * 100).round(2),
})
print(distribution.to_string())

print("\nMissing values — top 10 columns:")
missing = df.isna().sum().sort_values(ascending=False)
print(missing.head(10).to_string())

# --------------------------------------------------
# 4. Numeric descriptive statistics
# --------------------------------------------------
numeric_columns = [
    col for col in [
        "Age",
        "Annual_Income",
        "Monthly_Inhand_Salary",
        "Num_Bank_Accounts",
        "Num_Credit_Card",
        "Interest_Rate",
        "Outstanding_Debt",
        "Credit_Utilization_Ratio",
        "Total_EMI_per_month",
        "Monthly_Balance",
    ]
    if col in df.columns
]

print("\n[3] NUMERIC SUMMARY")

if numeric_columns:
    numeric_df = df[numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    print(
        numeric_df.describe()
        .round(2)
        .to_string()
    )

print("\nDiagnostics completed. Saved model artifacts were not changed.")
