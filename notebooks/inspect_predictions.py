
import sys
import numpy as np
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ERROR_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "final_extra_trees_error_analysis.csv"
)

# --------------------------------------------------
# 2. Load error analysis data
# --------------------------------------------------

print("\nLoading prediction results...")
print("=" * 60)

df = pd.read_csv(ERROR_FILE)

print("Data loaded successfully!")
print("Dataset shape:", df.shape)

# --------------------------------------------------
# 3. Calculate correlation
# --------------------------------------------------

correlation = df["actual_price"].corr(
    df["predicted_price"]
)

print("\nActual vs Predicted Correlation")
print("-" * 50)

print(f"Correlation: {correlation:.4f}")

# --------------------------------------------------
# 4. Calculate percentage errors
# --------------------------------------------------

df["absolute_percentage_error"] = (
    np.abs(
        df["actual_price"] - df["predicted_price"]
    )
    / df["actual_price"]
) * 100

# --------------------------------------------------
# 5. Calculate predictions within error limits
# --------------------------------------------------

total_predictions = len(df)

thresholds = [10, 20, 30]

print("\nPredictions Within Percentage Error Limits")
print("-" * 60)

for threshold in thresholds:

    accurate_predictions = (
        df["absolute_percentage_error"] <= threshold
    ).sum()

    percentage = (
        accurate_predictions / total_predictions
    ) * 100

    print(
        f"Within {threshold}% error: "
        f"{accurate_predictions:,} "
        f"({percentage:.2f}%)"
    )

# --------------------------------------------------
# 6. Percentage error summary
# --------------------------------------------------

print("\nPercentage Error Summary")
print("-" * 50)

print(
    df["absolute_percentage_error"].describe()
)

# --------------------------------------------------
# 7. Best and worst predictions
# --------------------------------------------------

print("\n10 Best Predictions")
print("-" * 60)

best_predictions = df.nsmallest(
    10,
    "absolute_percentage_error"
)

print(
    best_predictions[
        [
            "actual_price",
            "predicted_price",
            "absolute_percentage_error"
        ]
    ].to_string(index=False)
)

print("\n10 Worst Predictions")
print("-" * 60)

worst_predictions = df.nlargest(
    10,
    "absolute_percentage_error"
)

print(
    worst_predictions[
        [
            "actual_price",
            "predicted_price",
            "absolute_percentage_error"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 8. Save detailed analysis
# --------------------------------------------------

output_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "prediction_accuracy_analysis.csv"
)

df.to_csv(output_path, index=False)

print("\nAnalysis saved successfully!")
print(output_path)

print("\nPrediction inspection completed!")
