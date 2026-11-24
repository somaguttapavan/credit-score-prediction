
from pathlib import Path
import warnings

import joblib
import pandas as pd
import sklearn

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

print("=" * 65)
print("CREDIT SCORE SYSTEM — PROJECT AUDIT")
print("=" * 65)

# 1. Environment
print("\n[1] ENVIRONMENT")
print("scikit-learn:", sklearn.__version__)
print("Project:", BASE_DIR)

# 2. Existing model artifacts
print("\n[2] MODEL ARTIFACTS")

artifact_names = [
    "credit_score_random_forest.pkl",
    "credit_score_preprocessor.pkl",
    "credit_score_label_encoder.pkl",
]

for name in artifact_names:
    path = ARTIFACTS_DIR / name
    print(f"{name}: {'FOUND' if path.exists() else 'MISSING'}")

if not all((ARTIFACTS_DIR / name).exists() for name in artifact_names):
    raise FileNotFoundError(
        "One or more required artifacts are missing. "
        "Check the artifacts folder."
    )

model = joblib.load(
    ARTIFACTS_DIR / "credit_score_random_forest.pkl"
)
preprocessor = joblib.load(
    ARTIFACTS_DIR / "credit_score_preprocessor.pkl"
)
label_encoder = joblib.load(
    ARTIFACTS_DIR / "credit_score_label_encoder.pkl"
)

print("\nModel type:", type(model).__name__)
print("Preprocessor type:", type(preprocessor).__name__)
print("Label encoder type:", type(label_encoder).__name__)
print("Expected feature count:", len(preprocessor.feature_names_in_))
print("Expected features:")

for index, feature in enumerate(preprocessor.feature_names_in_, start=1):
    print(f"  {index:02d}. {feature}")

print("Output classes:", list(label_encoder.classes_))

# 3. Dataset inventory
print("\n[3] DATASET FILES")

if not DATA_DIR.exists():
    print("Data directory not found.")
else:
    csv_files = sorted(DATA_DIR.rglob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
    else:
        for path in csv_files:
            relative_path = path.relative_to(BASE_DIR)

            try:
                sample = pd.read_csv(path, nrows=5, low_memory=False)
                print(f"\nFile: {relative_path}")
                print("Columns:", len(sample.columns))
                print("Column names:", list(sample.columns))

                if "Credit_Score" in sample.columns:
                    print("Target column: Credit_Score")

            except Exception as exc:
                print(f"Could not inspect {relative_path}: {exc}")

# 4. Check for missing engineered source columns
print("\n[4] FEATURE ENGINEERING CHECK")

required_source_columns = [
    "Credit_History_Age",
    "Type_of_Loan",
]

for column in required_source_columns:
    print(f"{column}: required to derive engineered features")

print("\nAudit complete. No files were modified.")
