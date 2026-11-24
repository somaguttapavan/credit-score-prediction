
from pathlib import Path
import re
import warnings

import joblib
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

# Load saved artifacts
artifacts_dir = Path("artifacts")

model = joblib.load(artifacts_dir / "credit_score_random_forest.pkl")
preprocessor = joblib.load(artifacts_dir / "credit_score_preprocessor.pkl")
label_encoder = joblib.load(artifacts_dir / "credit_score_label_encoder.pkl")

# Load original dataset
df = pd.read_csv("data/raw/train.csv", low_memory=False)

# Convert credit history age to total months
def history_to_months(value):
    if pd.isna(value):
        return None

    text = str(value)
    years = re.search(r"(\d+)\s*Years?", text, re.IGNORECASE)
    months = re.search(r"(\d+)\s*Months?", text, re.IGNORECASE)

    if not years and not months:
        return None

    return (int(years.group(1)) if years else 0) * 12 + (
        int(months.group(1)) if months else 0
    )

df["Credit_History_Months"] = df["Credit_History_Age"].apply(
    history_to_months
)

# Count distinct loan types in Type_of_Loan
def count_loan_types(value):
    if pd.isna(value):
        return None

    text = str(value).strip()

    if not text or text.lower() in {"nan", "not specified"}:
        return None

    return len({
        loan.strip().lower()
        for loan in re.split(r",|\band\b", text, flags=re.IGNORECASE)
        if loan.strip()
    })

df["Number_of_Loan_Types"] = df["Type_of_Loan"].apply(
    count_loan_types
)

# Select features in the exact order expected by the preprocessor
feature_columns = list(preprocessor.feature_names_in_)
missing = [col for col in feature_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing required features: {missing}")

X = df[feature_columns].iloc[[0]].copy()

# Transform and predict
X_transformed = preprocessor.transform(X)
prediction_encoded = model.predict(X_transformed)
prediction = label_encoder.inverse_transform(prediction_encoded)

print("Input features prepared:", X.shape)
print("Transformed features shape:", X_transformed.shape)
print("Predicted credit score:", prediction[0])

if hasattr(model, "predict_proba"):
    probabilities = model.predict_proba(X_transformed)[0]
    print("\nPrediction probabilities:")

    for class_name, probability in zip(label_encoder.classes_, probabilities):
        print(f"{class_name}: {probability:.2%}")
