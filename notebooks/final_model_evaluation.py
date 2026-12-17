
import sys
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesRegressor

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

print("\nLoading and cleaning dataset...")
print("=" * 60)

df = load_data()
df = clean_data(df)

X, y = prepare_features_target(df)

print("\nDataset loaded successfully!")
print("X shape:", X.shape)
print("y shape:", y.shape)


# --------------------------------------------------
# 3. Create stratification categories
# --------------------------------------------------

price_categories = pd.qcut(y, q=5)

combined_strata = (
    df["city"].astype(str)
    + "_"
    + price_categories.astype(str)
)


# --------------------------------------------------
# 4. Split data into 70/15/15
#    EXACTLY like the tuning script
# --------------------------------------------------

print("\nSplitting dataset...")
print("=" * 60)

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
# 5. Create preprocessing pipeline
# --------------------------------------------------

num_features, cat_features = get_feature_types()

preprocessor = create_preprocessor(
    num_features,
    cat_features
)


# --------------------------------------------------
# 6. Build final Extra Trees pipeline
# --------------------------------------------------

final_model = Pipeline([
    ("preprocessor", preprocessor),

    ("model", ExtraTreesRegressor(
        n_estimators=100,
        max_depth=40,
        min_samples_split=5,
        min_samples_leaf=1,
        max_features=1.0,
        bootstrap=False,
        random_state=42,
        n_jobs=-1
    ))
])


# --------------------------------------------------
# 7. Train on training data only
# --------------------------------------------------

print("\nTraining Final Extra Trees Model...")
print("=" * 60)

start_time = time.time()

final_model.fit(X_train, y_train)

training_time = time.time() - start_time

print(f"Training completed in {training_time:.2f} seconds")


# --------------------------------------------------
# 8. Make predictions
# --------------------------------------------------

print("\nMaking Training and Validation Predictions...")

y_train_pred = final_model.predict(X_train)
y_val_pred = final_model.predict(X_val)


# --------------------------------------------------
# 9. Evaluate test set
# --------------------------------------------------

print("\nMaking Final Test Predictions...")

y_test_pred = final_model.predict(X_test)


# --------------------------------------------------
# 10. Evaluation function
# --------------------------------------------------

def evaluate_model(y_true, y_pred, dataset_name):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    print(f"\n{dataset_name} Performance")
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
# 11. Evaluate all three datasets
# --------------------------------------------------

train_results = evaluate_model(
    y_train,
    y_train_pred,
    "Training"
)

val_results = evaluate_model(
    y_val,
    y_val_pred,
    "Validation"
)

test_results = evaluate_model(
    y_test,
    y_test_pred,
    "Final Test"
)


# --------------------------------------------------
# 12. Save evaluation results
# --------------------------------------------------

results_df = pd.DataFrame([
    train_results,
    val_results,
    test_results
])

output_dir = PROJECT_ROOT / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

results_path = output_dir / "final_extra_trees_evaluation.csv"

results_df.to_csv(results_path, index=False)


# --------------------------------------------------
# 13. Save final trained pipeline
# --------------------------------------------------

models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / "final_extra_trees_model.joblib"

joblib.dump(final_model, model_path)


# --------------------------------------------------
# 14. Display saved files
# --------------------------------------------------

print("\nFiles saved successfully!")
print("-" * 50)

print("Evaluation:", results_path)
print("Final model:", model_path)

print("\nFinal Extra Trees Evaluation Completed!")
