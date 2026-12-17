
import sys
import re
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==================================================
# 1. PROJECT PATHS AND IMPORTS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import load_data, clean_data


MODEL_PATH = (
    PROJECT_ROOT / "models" / "final_extra_trees_model.joblib"
)

EXTERNAL_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "external_test_data.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "external_test_predictions.csv"
)


# ==================================================
# 2. LOAD SAVED MODEL
# ==================================================

print("\nLoading saved Extra Trees model...")
print("=" * 70)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")


# ==================================================
# 3. LOAD EXTERNAL TEST DATA
# ==================================================

print("\nLoading external test data...")
print("=" * 70)

if not EXTERNAL_DATA_PATH.exists():
    raise FileNotFoundError(
        f"External CSV not found: {EXTERNAL_DATA_PATH}"
    )

external_df = pd.read_csv(EXTERNAL_DATA_PATH)

print("External dataset loaded!")
print("Shape:", external_df.shape)


required_columns = [
    "property_type",
    "city",
    "source_location",
    "area_in_marla",
    "bedrooms",
    "baths",
    "actual_price"
]

missing_columns = [
    col for col in required_columns
    if col not in external_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# Check invalid actual prices
if (external_df["actual_price"] <= 0).any():
    raise ValueError("Actual prices must be greater than zero.")


# ==================================================
# 4. LOAD ORIGINAL CLEANED DATASET
# ==================================================

print("\nLoading original cleaned dataset...")
print("=" * 70)

original_df = clean_data(load_data())

print("Original dataset loaded:", original_df.shape)


# ==================================================
# 5. NORMALIZE LOCATION NAMES
# ==================================================

def normalize_location(value):

    value = str(value).lower().strip()

    value = re.sub(r"[^a-z0-9]", "", value)

    return value


original_df["normalized_location"] = (
    original_df["location"].apply(normalize_location)
)

external_df["normalized_location"] = (
    external_df["source_location"].apply(normalize_location)
)


# ==================================================
# 6. MAP SUB-SECTORS TO MAIN SECTORS
# ==================================================

sector_mapping = {
    "g91": "g9",
    "i102": "i10"
}

external_df["match_location"] = (
    external_df["normalized_location"].replace(sector_mapping)
)

original_df["match_location"] = (
    original_df["normalized_location"]
)


# ==================================================
# 7. CREATE LOCATION INFORMATION
# ==================================================

location_info = (
    original_df
    .groupby(["city", "match_location"])
    .agg(
        location_grouped=("location_grouped", "first"),
        latitude=("latitude", "median"),
        longitude=("longitude", "median"),
        matched_original_location=("location", "first")
    )
    .reset_index()
)


# ==================================================
# 8. MATCH EXTERNAL LOCATIONS
# ==================================================

external_df = external_df.merge(
    location_info,
    on=["city", "match_location"],
    how="left",
    validate="many_to_one"
)


# ==================================================
# 9. CHECK LOCATION MATCHING
# ==================================================

print("\nLOCATION MATCHING RESULTS")
print("=" * 90)

print(
    external_df[
        [
            "city",
            "source_location",
            "matched_original_location",
            "location_grouped",
            "latitude",
            "longitude"
        ]
    ].drop_duplicates().to_string(index=False)
)


missing_locations = external_df[
    external_df[
        ["location_grouped", "latitude", "longitude"]
    ].isna().any(axis=1)
]

if not missing_locations.empty:

    print("\nUNMATCHED LOCATIONS")
    print(
        missing_locations[
            ["city", "source_location"]
        ].drop_duplicates().to_string(index=False)
    )

    raise ValueError(
        "Some locations are still unmatched."
    )

print("\nAll locations matched successfully!")


# ==================================================
# 10. PREPARE MODEL FEATURES
# ==================================================

feature_columns = [
    "property_type",
    "city",
    "location_grouped",
    "latitude",
    "longitude",
    "bedrooms",
    "baths",
    "area_in_marla"
]

X_external = external_df[feature_columns].copy()

y_actual = external_df["actual_price"]


print("\nExternal model input:")
print("=" * 70)

print(X_external.to_string(index=False))


# ==================================================
# 11. MAKE PREDICTIONS
# ==================================================

print("\nMaking external predictions...")
print("=" * 70)

y_predicted = model.predict(X_external)


# ==================================================
# 12. COMPARE ACTUAL AND PREDICTED PRICES
# ==================================================

results = external_df[
    [
        "city",
        "source_location",
        "location_grouped",
        "area_in_marla",
        "bedrooms",
        "baths",
        "actual_price"
    ]
].copy()

results["predicted_price"] = y_predicted

results["absolute_error"] = np.abs(
    y_actual.to_numpy() - y_predicted
)

results["percentage_error"] = (
    results["absolute_error"] / y_actual.to_numpy()
) * 100


# ==================================================
# 13. DISPLAY PREDICTIONS
# ==================================================

print("\nEXTERNAL TEST PREDICTIONS")
print("=" * 120)

display_columns = [
    "city",
    "source_location",
    "area_in_marla",
    "actual_price",
    "predicted_price",
    "absolute_error",
    "percentage_error"
]

print(
    results[display_columns]
    .round(2)
    .to_string(index=False)
)


# ==================================================
# 14. CALCULATE PERFORMANCE METRICS
# ==================================================

mae = mean_absolute_error(y_actual, y_predicted)

mse = mean_squared_error(y_actual, y_predicted)

rmse = np.sqrt(mse)

mape = np.mean(
    np.abs(
        (y_actual.to_numpy() - y_predicted)
        / y_actual.to_numpy()
    )
) * 100


print("\nEXTERNAL TEST PERFORMANCE")
print("=" * 70)

print(f"MAE:  PKR {mae:,.2f}")
print(f"MSE:  {mse:,.2f}")
print(f"RMSE: PKR {rmse:,.2f}")
print(f"MAPE: {mape:.2f}%")


# ==================================================
# 15. SAVE RESULTS
# ==================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

results.to_csv(OUTPUT_PATH, index=False)

print("\nExternal predictions saved successfully!")
print(OUTPUT_PATH)

print("\nExternal testing completed!")
