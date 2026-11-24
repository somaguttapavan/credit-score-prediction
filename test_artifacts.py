
from pathlib import Path
import joblib
import sklearn

ARTIFACTS_DIR = Path("artifacts")

files = {
    "model": "credit_score_random_forest.pkl",
    "preprocessor": "credit_score_preprocessor.pkl",
    "encoder": "credit_score_label_encoder.pkl",
}

print("scikit-learn version:", sklearn.__version__)

loaded = {}

for name, filename in files.items():
    path = ARTIFACTS_DIR / filename
    print(f"\nChecking {filename}")

    if not path.exists():
        print("ERROR: File not found:", path.resolve())
        continue

    try:
        loaded[name] = joblib.load(path)
        print("Loaded successfully:", type(loaded[name]).__name__)
    except Exception as exc:
        print("LOAD ERROR:", repr(exc))

if len(loaded) == 3:
    print("\nAll three artifacts loaded successfully.")
else:
    print("\nSome artifacts are missing or failed to load.")
