
import sys
import time
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. Import preprocessing functions
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import (
    load_data,
    clean_data,
    prepare_features_target,
    get_feature_types,
    create_preprocessor
)


# --------------------------------------------------
# 2. Load and clean data
# --------------------------------------------------

df = load_data()
clean_df = clean_data(df)

X, y = prepare_features_target(clean_df)


# --------------------------------------------------
# 3. Create stratification categories
# --------------------------------------------------

price_categories = pd.qcut(y, q=5)

combined_strata = (
    clean_df["city"].astype(str)
    + "_"
    + price_categories.astype(str)
)


# --------------------------------------------------
# 4. Split data into 70/15/15
# --------------------------------------------------

# First split: 70% training, 30% temporary

X_train, X_temp, y_train, y_temp, strata_train, strata_temp = train_test_split(
    X,
    y,
    combined_strata,
    test_size=0.30,
    random_state=42,
    stratify=combined_strata
)


# Second split: 15% validation, 15% testing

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
# 5. Create preprocessing pipeline
# --------------------------------------------------

numerical_features, categorical_features = get_feature_types()

preprocessor = create_preprocessor(
    numerical_features,
    categorical_features
)


# --------------------------------------------------
# 6. Transform data
# --------------------------------------------------

# Fit preprocessing only on training data

X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation and testing data

X_val_transformed = preprocessor.transform(X_val)

X_test_transformed = preprocessor.transform(X_test)


# --------------------------------------------------
# 7. Convert sparse matrices to dense arrays
# --------------------------------------------------

X_train_transformed = X_train_transformed.toarray()

X_val_transformed = X_val_transformed.toarray()

X_test_transformed = X_test_transformed.toarray()


print("\nPreprocessing completed!")

print("Training transformed:", X_train_transformed.shape)
print("Validation transformed:", X_val_transformed.shape)
print("Testing transformed:", X_test_transformed.shape)


# --------------------------------------------------
# 8. Create HistGradientBoosting Regressor
# --------------------------------------------------

model = HistGradientBoostingRegressor(
    max_iter=100,
    learning_rate=0.1,
    max_leaf_nodes=31,
    max_depth=None,
    min_samples_leaf=20,
    l2_regularization=0.0,
    early_stopping=False,
    random_state=42
)


# --------------------------------------------------
# 9. Train model
# --------------------------------------------------

print("\nTraining HistGradientBoosting Regressor...")

start_time = time.time()

model.fit(X_train_transformed, y_train)

training_time = time.time() - start_time

print(f"Training completed in {training_time:.2f} seconds")


# --------------------------------------------------
# 10. Make predictions
# --------------------------------------------------

y_train_pred = model.predict(X_train_transformed)

y_val_pred = model.predict(X_val_transformed)


# --------------------------------------------------
# 11. Evaluation function
# --------------------------------------------------

def evaluate_model(y_true, y_pred, dataset_name):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    print(f"\nHistGradientBoosting - {dataset_name} Performance")
    print("-" * 50)

    print(f"MAE:  {mae:,.2f}")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Model": "HistGradientBoosting",
        "Dataset": dataset_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Training Time": training_time
    }


# --------------------------------------------------
# 12. Evaluate training performance
# --------------------------------------------------

train_results = evaluate_model(
    y_train,
    y_train_pred,
    "Training"
)


# --------------------------------------------------
# 13. Evaluate validation performance
# --------------------------------------------------

val_results = evaluate_model(
    y_val,
    y_val_pred,
    "Validation"
)


# --------------------------------------------------
# 14. Save results
# --------------------------------------------------

results = pd.DataFrame([
    train_results,
    val_results
])


output_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "day25_hist_gradient_boosting_results.csv"
)


results.to_csv(
    output_path,
    index=False
)


print("\nResults saved successfully!")

print("Saved at:", output_path)
