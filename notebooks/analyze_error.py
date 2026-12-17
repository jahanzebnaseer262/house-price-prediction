
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------
# Step 1: Define project paths
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "test_predictions.csv"
)

# --------------------------------
# Step 2: Load test predictions
# --------------------------------

error_df = pd.read_csv(PREDICTIONS_PATH, index_col=0)

# --------------------------------
# Step 3: Filter Farm Houses
# --------------------------------

farmhouse_df = error_df[
    error_df['property_type'] == 'Farm House'
].copy()

print("Total Farm Houses in test data:", len(farmhouse_df))

# --------------------------------
# Step 4: Calculate absolute errors
# --------------------------------

farmhouse_df['Absolute Error'] = (
    farmhouse_df['Actual Price'] -
    farmhouse_df['Predicted Price']
).abs()

# --------------------------------
# Step 5: Descriptive error analysis
# --------------------------------

print("\nFarm House Error Statistics:")

print(
    farmhouse_df['Absolute Error'].describe(
        percentiles=[0.25, 0.50, 0.75]
    ).round(2)
)

# Count errors above selected thresholds
thresholds = [
    20_000_000,
    50_000_000,
    100_000_000
]

print("\nErrors Above Thresholds:")

for threshold in thresholds:
    count = (
        farmhouse_df['Absolute Error'] > threshold
    ).sum()

    print(
        f"Above Rs {threshold:,.0f}: {count} properties"
    )

# --------------------------------
# Step 6: Sort largest errors
# --------------------------------

farmhouse_df = farmhouse_df.sort_values(
    by='Absolute Error',
    ascending=False
)

# --------------------------------
# Step 7: Display 20 largest errors
# --------------------------------

columns_to_display = [
    'city',
    'location_grouped',
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla',
    'Actual Price',
    'Predicted Price',
    'Absolute Error'
]

print("\n20 Largest Farm House Prediction Errors:")

print(
    farmhouse_df[columns_to_display]
    .head(20)
    .round(2)
    .to_string()
)

# --------------------------------
# Step 8: Retrieve original listing URLs
# --------------------------------

# Load original raw data
raw_path = PROJECT_ROOT / "data" / "raw" / "zameen-updated.csv"

raw_df = pd.read_csv(raw_path)

# Match original rows using their original pandas indices
farmhouse_indices = farmhouse_df.head(20).index

listing_df = raw_df.loc[
    farmhouse_indices,
    ['property_type', 'city', 'location', 'price',
     'area', 'bedrooms', 'baths', 'page_url']
].copy()

print("\nOriginal Zameen Listings for 20 Largest Errors:")

pd.set_option('display.max_colwidth', None)

# print(listing_df.to_string())

# --------------------------------
# Step 9: Save results
# --------------------------------

output_path = (
    PROJECT_ROOT / "data" / "processed" /
    "farmhouse_largest_errors.csv"
)

listing_df.to_csv(output_path, index=True)

# print("\nFarmhouse error analysis saved to:")
# print(output_path)
print(raw_df.loc[142777, [
    'property_type',
    'city',
    'location',
    'area',
    'price',
    'page_url'
]].to_string())