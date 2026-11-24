from pathlib import Path
import pandas as pd

data_path = Path("data/raw/train.csv")

print("Current folder:", Path.cwd())
print("Dataset path:", data_path.resolve())
print("Dataset exists:", data_path.exists())

if data_path.exists():
    df = pd.read_csv(data_path)
    print("Dataset shape:", df.shape)
    print(df.head())
else:
    print("ERROR: train.csv was not found.")
    print("Place train.csv inside the data/raw folder.")