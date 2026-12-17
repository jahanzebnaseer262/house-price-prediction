import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

input_path = (
    PROJECT_ROOT / "data" / "processed"
    / "high_price_rental_candidates.csv"
)

output_path = (
    PROJECT_ROOT / "data" / "processed"
    / "reviewed_high_price_rentals.csv"
)

df = pd.read_csv(input_path, index_col=0)

rental_indices = [99553, 117465, 165276, 88292]

df["classification"] = "Sale"
df["verified"] = "Yes"
df["notes"] = "Original Zameen page title identifies listing as For Sale"

df.loc[rental_indices, "classification"] = "Rental"
df.loc[rental_indices, "notes"] = (
    "Original Zameen page title identifies listing as For Rent"
)

df.to_csv(output_path, index=True)

print("Classification summary:")
print(df["classification"].value_counts())
print("\nSaved to:", output_path)