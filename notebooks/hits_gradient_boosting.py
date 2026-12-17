
import sys
import time
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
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
# 2. Load and clean dataset
# --------------------------------------------------

df = load_data()
df = clean_data(df)

X, y = prepare_features_target(df)

print("\nFeatures and target prepared successfully!")
print("X shape:", X.shape)
print("y shape:", y.shape)

# --------------------------------------------------
# 3. Create 70/15/15 train-validation-test split
# --------------------------------------------------

price_categories = pd.qcut(
    y,
    q=5,
    labels=False,
    duplicates="drop"
)

combined_strata = (
    df["city"].astype(str) + "_" +
    price_categories.astype(str)
)

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp, strata_train, strata_temp = (
    train_test_split(
        X,
        y,
        combined_strata,
        test_size=0.30,
        random_state=42,
        stratify=combined_strata
    )
)

# Second split: 15% validation, 15% testing
# Split the temporary 30% equally

temp_price_categories = pd.qcut(
    y_temp,
    q=5,
    labels=False,
    duplicates="drop"
)

temp_strata = (
    X_temp["city"].astype(str) + "_" +
    temp_price_categories.astype(str)
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=temp_strata
)

print("\nDataset Split:")
print("-" * 50)
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# --------------------------------------------------
# 4. Create preprocessing pipeline
# --------------------------------------------------

num_features, cat_features = get_feature_types()

preprocessor = create_preprocessor(
    num_features,
    cat_features
)

# --------------------------------------------------
# 5. Convert sparse matrix to dense matrix
# --------------------------------------------------

def to_dense(X):
    if hasattr(X, "toarray"):
        return X.toarray()

    return X

# --------------------------------------------------
# 6. Create complete ML pipeline
# --------------------------------------------------

pipeline = Pipeline([
    ("preprocessor", preprocessor),

    ("to_dense", FunctionTransformer(to_dense)),

    ("model", HistGradientBoostingRegressor(
        random_state=42
    ))
])

# --------------------------------------------------
# 7. Define hyperparameter search space
# --------------------------------------------------

param_distributions = {
    "model__max_iter": [100, 200, 300],

    "model__learning_rate": [0.03, 0.05, 0.1],

    "model__max_leaf_nodes": [15, 31, 50],

    "model__max_depth": [None, 10, 20],

    "model__min_samples_leaf": [10, 20, 30],

    "model__l2_regularization": [0, 1, 5, 10]
}

# --------------------------------------------------
# 8. RandomizedSearchCV
# --------------------------------------------------

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=10,
    cv=3,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
    verbose=2,
    return_train_score=True,
    refit=True
)

print("\nStarting HistGradientBoosting Hyperparameter Tuning...")
print("=" * 60)

start_time = time.time()

random_search.fit(X_train, y_train)

end_time = time.time()

print("\nHyperparameter tuning completed!")

print(
    f"Total Tuning Time: "
    f"{end_time - start_time:.2f} seconds"
)

# --------------------------------------------------
# 9. Display best hyperparameters
# --------------------------------------------------

print("\nBest Hyperparameters:")
print("-" * 50)

for parameter, value in random_search.best_params_.items():
    print(f"{parameter}: {value}")

print(
    f"\nBest Cross-Validation R2: "
    f"{random_search.best_score_:.4f}"
)

# --------------------------------------------------
# 10. Get best model
# --------------------------------------------------

best_model = random_search.best_estimator_

# --------------------------------------------------
# 11. Make predictions
# --------------------------------------------------

print("\nMaking Predictions...")
print("=" * 60)

y_train_pred = best_model.predict(X_train)
y_val_pred = best_model.predict(X_val)

# --------------------------------------------------
# 12. Evaluation function
# --------------------------------------------------

def evaluate_model(y_true, y_pred, dataset_name):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    print(f"\nHistGradientBoosting Tuned - {dataset_name}")
    print("-" * 55)

    print(f"MAE:  {mae:,.2f}")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Dataset": dataset_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

# --------------------------------------------------
# 13. Evaluate training and validation
# --------------------------------------------------

train_results = evaluate_model(
    y_train,
    y_train_pred,
    "Training Performance"
)

val_results = evaluate_model(
    y_val,
    y_val_pred,
    "Validation Performance"
)

# --------------------------------------------------
# 14. Save evaluation results
# --------------------------------------------------

results_df = pd.DataFrame([
    train_results,
    val_results
])

results_path = (
    PROJECT_ROOT /
    "data" /
    "processed" /
    "day25_hist_gradient_boosting_tuned_results.csv"
)

results_df.to_csv(results_path, index=False)

# --------------------------------------------------
# 15. Save cross-validation results
# --------------------------------------------------

cv_results_df = pd.DataFrame(random_search.cv_results_)

cv_results_path = (
    PROJECT_ROOT /
    "data" /
    "processed" /
    "day25_hist_gradient_boosting_cv_results.csv"
)

cv_results_df.to_csv(cv_results_path, index=False)

print("\nEvaluation results saved at:")
print(results_path)

print("\nCross-validation results saved at:")
print(cv_results_path)
