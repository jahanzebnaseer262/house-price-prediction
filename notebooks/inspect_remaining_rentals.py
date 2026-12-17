import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "potential_actual_rentals.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "remaining_rental_candidates.csv"
)

# Load potential rental records
df = pd.read_csv(INPUT_PATH, index_col=0)

# Remove the 19 high-price records already reviewed
reviewed_indices = pd.read_csv(
    PROJECT_ROOT / "data" / "processed"
    / "reviewed_high_price_rentals.csv",
    index_col=0
).index

remaining_df = df.drop(index=reviewed_indices, errors="ignore").copy()

# Add manual review columns
remaining_df["classification"] = ""
remaining_df["verified"] = ""
remaining_df["notes"] = ""

# Sort by price, highest first
remaining_df = remaining_df.sort_values(
    by="price",
    ascending=False
)

columns = [
    "property_type",
    "price",
    "location",
    "city",
    "area_in_marla",
    "page_url",
    "classification",
    "verified",
    "notes"
]

remaining_df = remaining_df[columns]

remaining_df.to_csv(OUTPUT_PATH, index=True)

print("=" * 60)
print("REMAINING RENTAL CANDIDATES")
print("=" * 60)

print("Total records:", len(remaining_df))
print(remaining_df.to_string())

print("\nSaved to:", OUTPUT_PATH)