
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import (
    load_data,
    clean_data,
    prepare_features_target,
    get_feature_types,
    create_preprocessor
)


# ============================================================
# 2. LOAD AND CLEAN DATA
# ============================================================

print("\nLoading Dataset")
print("=" * 60)

df = load_data()
df = clean_data(df)

print("\nCleaned Dataset Shape:", df.shape)


# ============================================================
# 3. PREPARE FEATURES AND TARGET
# ============================================================

X, y = prepare_features_target(df)

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)


# ============================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\nDataset Splitting")
print("=" * 60)

price_bins = pd.qcut(
    y,
    q=5,
    labels=False,
    duplicates="drop"
)

stratify_column = (
    df.loc[X.index, "city"].astype(str)
    + "_"
    + price_bins.astype(str)
)

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=stratify_column
)

# Prepare temporary stratification values
stratify_temp = stratify_column.loc[X_temp.index]

# Second split: 15% validation and 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=stratify_temp
)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ============================================================
# 5. PREPROCESSING
# ============================================================

print("\nPreprocessing")
print("=" * 60)

numerical_features, categorical_features = get_feature_types()

preprocessor = create_preprocessor(
    numerical_features,
    categorical_features
)

# Fit only on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation data
X_val_transformed = preprocessor.transform(X_val)

print("Training transformed shape:", X_train_transformed.shape)
print("Validation transformed shape:", X_val_transformed.shape)


# ============================================================
# 6. CONVERT SPARSE MATRICES TO DENSE FLOAT32
# ============================================================

print("\nConverting Data")
print("=" * 60)


def convert_to_dense_float32(X):
    """
    Convert sparse or dense data into a dense float32 array.
    """

    if sparse.issparse(X):
        X = X.astype(np.float32).toarray()
    else:
        X = np.asarray(X, dtype=np.float32)

    return X


# Estimate memory required for dense matrices
train_memory_mb = (
    X_train_transformed.shape[0]
    * X_train_transformed.shape[1]
    * 4
    / (1024 ** 2)
)

val_memory_mb = (
    X_val_transformed.shape[0]
    * X_val_transformed.shape[1]
    * 4
    / (1024 ** 2)
)

print(f"Estimated training memory: {train_memory_mb:.2f} MB")
print(f"Estimated validation memory: {val_memory_mb:.2f} MB")

# Convert matrices
X_train_dense = convert_to_dense_float32(X_train_transformed)
X_val_dense = convert_to_dense_float32(X_val_transformed)

print("Training dense shape:", X_train_dense.shape)
print("Validation dense shape:", X_val_dense.shape)


# ============================================================
# 7. GRADIENT BOOSTING MODEL WITH EARLY STOPPING
# ============================================================

print("\nTraining Gradient Boosting Regressor")
print("=" * 60)

model = GradientBoostingRegressor(
    n_estimators=500,
    learning_rate=0.1,
    max_depth=3,
    subsample=0.8,
    loss="squared_error",
    random_state=42,

    # Early Stopping
    n_iter_no_change=10,
    validation_fraction=0.1
)

# Measure training time
start_time = time.perf_counter()

model.fit(
    X_train_dense,
    y_train
)

end_time = time.perf_counter()

training_time = end_time - start_time

print("Model training completed!")
print(f"Training Time: {training_time:.2f} seconds")

print("Maximum Trees:", model.n_estimators)
print("Actually Trained Trees:", model.n_estimators_)


# ============================================================
# 8. TRAINING AND VALIDATION PREDICTIONS
# ============================================================

print("\nMaking Predictions")
print("=" * 60)

# Predictions on training data
y_train_pred = model.predict(X_train_dense)

# Predictions on validation data
y_val_pred = model.predict(X_val_dense)


# ============================================================
# 9. MODEL EVALUATION
# ============================================================

# Training metrics
train_mae = mean_absolute_error(
    y_train,
    y_train_pred
)

train_mse = mean_squared_error(
    y_train,
    y_train_pred
)

train_rmse = np.sqrt(train_mse)

train_r2 = r2_score(
    y_train,
    y_train_pred
)


# Validation metrics
val_mae = mean_absolute_error(
    y_val,
    y_val_pred
)

val_mse = mean_squared_error(
    y_val,
    y_val_pred
)

val_rmse = np.sqrt(val_mse)

val_r2 = r2_score(
    y_val,
    y_val_pred
)


# Display training performance
print("\nGradient Boosting - Training Performance")
print("-" * 60)

print(f"MAE:  {train_mae:,.2f}")
print(f"MSE:  {train_mse:,.2f}")
print(f"RMSE: {train_rmse:,.2f}")
print(f"R2:   {train_r2:.4f}")


# Display validation performance
print("\nGradient Boosting - Validation Performance")
print("-" * 60)

print(f"MAE:  {val_mae:,.2f}")
print(f"MSE:  {val_mse:,.2f}")
print(f"RMSE: {val_rmse:,.2f}")
print(f"R2:   {val_r2:.4f}")

print(f"\nTraining Time: {training_time:.2f} seconds")


# ============================================================
# 10. SAVE RESULTS
# ============================================================

print("\nSaving Results")
print("=" * 60)

results = pd.DataFrame([{
    "model": "Gradient Boosting",

    "max_estimators": model.n_estimators,
    "actual_estimators": model.n_estimators_,
    "learning_rate": model.learning_rate,
    "max_depth": model.max_depth,
    "subsample": model.subsample,
    "loss": model.loss,

    "n_iter_no_change": model.n_iter_no_change,
    "validation_fraction": model.validation_fraction,

    "train_MAE": train_mae,
    "train_MSE": train_mse,
    "train_RMSE": train_rmse,
    "train_R2": train_r2,

    "val_MAE": val_mae,
    "val_MSE": val_mse,
    "val_RMSE": val_rmse,
    "val_R2": val_r2,

    "training_time_seconds": training_time
}])

output_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "day25_gradient_boosting_early_stopping_results.csv"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    output_path,
    index=False
)

print("Results saved to:", output_path)

print("\nExperiment Completed!")
