
from pathlib import Path
import joblib

preprocessor = joblib.load(
    Path("artifacts") / "credit_score_preprocessor.pkl"
)

print("Expected input features:\n")

for name, transformer, columns in preprocessor.transformers_:
    if name == "remainder" and transformer == "drop":
        continue
    print(f"\nTransformer: {name}")
    print("Columns:", list(columns))

print("\nAll expected features:")
print(list(preprocessor.feature_names_in_))
