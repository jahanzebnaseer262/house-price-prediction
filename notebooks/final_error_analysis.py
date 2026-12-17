
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. Project paths and imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import (
    load_data,
    clean_data,
    prepare_features_target
)


# --------------------------------------------------
# 2. Create output directory
# --------------------------------------------------

output_dir = (
    PROJECT_ROOT /
    "data" /
    "processed"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 3. Load and clean dataset
# --------------------------------------------------

print("\nLoading dataset...")
print("=" * 60)

df = load_data()
df = clean_data(df)

X, y = prepare_features_target(df)

print("Dataset loaded successfully!")
print("X shape:", X.shape)
print("y shape:", y.shape)


# --------------------------------------------------
# 4. Recreate EXACT same 70/15/15 split
# --------------------------------------------------

print("\nCreating dataset split...")
print("=" * 60)

price_categories = pd.qcut(y, q=5)

combined_strata = (
    df["city"].astype(str)
    + "_"
    + price_categories.astype(str)
)

X_train, X_temp, y_train, y_temp, strata_train, strata_temp = train_test_split(
    X,
    y,
    combined_strata,
    test_size=0.30,
    random_state=42,
    stratify=combined_strata
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=strata_temp
)

print("\nDataset Split:")
print("-" * 50)
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------------------------
# 5. Load saved Extra Trees model
# --------------------------------------------------

print("\nLoading saved Extra Trees model...")

model_path = (
    PROJECT_ROOT /
    "models" /
    "final_extra_trees_model.joblib"
)

final_model = joblib.load(model_path)

print("Model loaded successfully!")


# --------------------------------------------------
# 6. Make predictions on test data
# --------------------------------------------------

print("\nMaking test predictions...")
print("=" * 60)

y_test_pred = final_model.predict(X_test)

print("Predictions completed!")


# --------------------------------------------------
# 7. Calculate evaluation metrics
# --------------------------------------------------

mae = mean_absolute_error(y_test, y_test_pred)

mse = mean_squared_error(y_test, y_test_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_test_pred)

print("\nTest Performance:")
print("-" * 50)

print(f"MAE:  {mae:,.2f}")
print(f"MSE:  {mse:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R2:   {r2:.4f}")


# --------------------------------------------------
# 8. Create error analysis DataFrame
# --------------------------------------------------

error_df = X_test.copy()

error_df["actual_price"] = y_test

error_df["predicted_price"] = y_test_pred

error_df["residual"] = (
    error_df["actual_price"]
    - error_df["predicted_price"]
)

error_df["absolute_error"] = (
    error_df["residual"].abs()
)

error_df["percentage_error"] = (
    error_df["absolute_error"]
    / error_df["actual_price"].abs()
) * 100


# --------------------------------------------------
# 9. Find and display top 20 largest errors
# --------------------------------------------------

print("\nTop 20 Largest Prediction Errors:")
print("=" * 110)

top_errors = error_df.nlargest(
    20,
    "absolute_error"
)

columns_to_display = [
    "city",
    "property_type",
    "area_in_marla",
    "actual_price",
    "predicted_price",
    "residual",
    "absolute_error",
    "percentage_error"
]

print(
    top_errors[columns_to_display].to_string(
        index=True
    )
)


# --------------------------------------------------
# 10. Residual summary
# --------------------------------------------------

print("\nResidual Summary:")
print("-" * 50)

print(error_df["residual"].describe())

underestimated = (
    error_df["residual"] > 0
).sum()

overestimated = (
    error_df["residual"] < 0
).sum()

perfect_predictions = (
    error_df["residual"] == 0
).sum()

print("\nUnderestimated properties:", underestimated)
print("Overestimated properties:", overestimated)
print("Exact predictions:", perfect_predictions)


# --------------------------------------------------
# 11. Retrieve original listing information
# --------------------------------------------------

print("\nOriginal Dataset Information - Top 20 Errors")
print("=" * 110)

original_columns = [
    "city",
    "location",
    "property_type",
    "price",
    "area_in_marla",
    "Area Size",
    "Area Type",
    "bedrooms",
    "baths",
    "latitude",
    "longitude",
    "page_url"
]

# Only select columns available in the cleaned dataset
available_columns = [
    column
    for column in original_columns
    if column in df.columns
]

# Retrieve original rows using their preserved indices
original_error_records = df.loc[
    top_errors.index,
    available_columns
].copy()

# Add model predictions and errors for convenient investigation
original_error_records["predicted_price"] = (
    top_errors["predicted_price"]
)

original_error_records["absolute_error"] = (
    top_errors["absolute_error"]
)

original_error_records["percentage_error"] = (
    top_errors["percentage_error"]
)

print(
    original_error_records.to_string(
        index=True
    )
)


# --------------------------------------------------
# 12. Actual vs Predicted scatter plot
# --------------------------------------------------

plt.figure(figsize=(10, 7))

plt.scatter(
    error_df["actual_price"],
    error_df["predicted_price"],
    alpha=0.35
)

min_price = min(
    error_df["actual_price"].min(),
    error_df["predicted_price"].min()
)

max_price = max(
    error_df["actual_price"].max(),
    error_df["predicted_price"].max()
)

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Price (PKR)")
plt.ylabel("Predicted Price (PKR)")
plt.title("Extra Trees: Actual vs Predicted Prices")

plt.legend()
plt.tight_layout()

plt.savefig(
    output_dir / "actual_vs_predicted.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 13. Full residual distribution
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    error_df["residual"],
    bins=50,
    edgecolor="black"
)

plt.axvline(
    x=0,
    linestyle="--",
    label="Zero Residual"
)

plt.xlabel("Residual (PKR)")
plt.ylabel("Frequency")
plt.title("Distribution of Prediction Residuals")

plt.legend()
plt.tight_layout()

plt.savefig(
    output_dir / "residual_distribution.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 14. Zoomed residual distribution
#     Central 99% of residuals
# --------------------------------------------------

lower_limit = error_df["residual"].quantile(0.005)

upper_limit = error_df["residual"].quantile(0.995)

plt.figure(figsize=(10, 6))

plt.hist(
    error_df["residual"],
    bins=50,
    range=(lower_limit, upper_limit),
    edgecolor="black"
)

plt.axvline(
    x=0,
    linestyle="--",
    label="Zero Residual"
)

plt.xlabel("Residual (PKR)")
plt.ylabel("Frequency")
plt.title("Zoomed Distribution of Prediction Residuals")

plt.legend()
plt.tight_layout()

plt.savefig(
    output_dir / "zoomed_residual_distribution.png",
    dpi=300
)

plt.show()


# --------------------------------------------------
# 15. Save complete error analysis
# --------------------------------------------------

error_analysis_path = (
    output_dir /
    "final_extra_trees_error_analysis.csv"
)

error_df.to_csv(
    error_analysis_path,
    index=True,
    index_label="original_index"
)


# --------------------------------------------------
# 16. Save top 20 prediction errors
# --------------------------------------------------

top_errors_path = (
    output_dir /
    "top_20_extra_trees_errors.csv"
)

top_errors.to_csv(
    top_errors_path,
    index=True,
    index_label="original_index"
)


# --------------------------------------------------
# 17. Save original listing information
# --------------------------------------------------

original_records_path = (
    output_dir /
    "top_20_original_listing_details.csv"
)

original_error_records.to_csv(
    original_records_path,
    index=True,
    index_label="original_index"
)


# --------------------------------------------------
# 18. Display saved files
# --------------------------------------------------

print("\nFiles saved successfully!")
print("=" * 60)

print("\n1. Complete error analysis:")
print(error_analysis_path)

print("\n2. Top 20 prediction errors:")
print(top_errors_path)

print("\n3. Original listing information:")
print(original_records_path)

print("\n4. Plots:")
print(output_dir / "actual_vs_predicted.png")
print(output_dir / "residual_distribution.png")
print(output_dir / "zoomed_residual_distribution.png")

print("\nFinal Error Analysis Completed!")
