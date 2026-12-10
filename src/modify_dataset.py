from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "data" / "raw" / "house_prices.csv"
df = pd.read_csv(path)
# Simulation d'une nouvelle collecte : les prix observés augmentent de 5 %.
df["price_mad"] = (df["price_mad"] * 1.05).round(0).astype(int)
df.to_csv(path, index=False)
print("Dataset modifié : augmentation simulée de 5 % des prix.")
