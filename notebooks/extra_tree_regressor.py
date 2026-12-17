
import sys
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline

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
# 2. Load and clean corrected dataset
# --------------------------------------------------

print("\nLoading and cleaning dataset...")
print("=" * 60)

df = load_data()
clean_df = clean_data(df)

X, y = prepare_features_target(clean_df)

print("Dataset loaded successfully!")
print("Features:", X.shape)
print("Target:", y.shape)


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

numerical_features, categorical_features = get_feature_types()

preprocessor = create_preprocessor(
    numerical_features,
    categorical_features
)


# --------------------------------------------------
# 6. Create final Extra Trees pipeline
# --------------------------------------------------

pipeline = Pipeline([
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
# 7. Train final model from scratch
# --------------------------------------------------

print("\nTraining Final Extra Trees Model...")
print("=" * 60)

start_time = time.time()

pipeline.fit(X_train, y_train)

training_time = time.time() - start_time

print("\nTraining completed!")
print(f"Training Time: {training_time:.2f} seconds")


# --------------------------------------------------
# 8. Make predictions
# --------------------------------------------------

print("\nMaking Predictions...")
print("=" * 60)

y_train_pred = pipeline.predict(X_train)
y_val_pred = pipeline.predict(X_val)
y_test_pred = pipeline.predict(X_test)


# --------------------------------------------------
# 9. Evaluate model
# --------------------------------------------------

def evaluate_model(y_true, y_pred, dataset_name):

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"\nExtra Trees - {dataset_name} Performance")
    print("-" * 55)

    print(f"MAE:  {mae:,.2f}")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R2:   {r2:.4f}")

    return {
        "Model": "Final Extra Trees",
        "Dataset": dataset_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Training Time": training_time
    }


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
    "Testing"
)


# --------------------------------------------------
# 10. Save evaluation results
# --------------------------------------------------

results = pd.DataFrame([
    train_results,
    val_results,
    test_results
])

output_dir = PROJECT_ROOT / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

results_path = output_dir / "final_extra_trees_results.csv"

results.to_csv(results_path, index=False)

print("\nEvaluation results saved at:")
print(results_path)


# --------------------------------------------------
# 11. Save final trained pipeline
# --------------------------------------------------

models_dir = PROJECT_ROOT / "models"
models_dir.mkdir(parents=True, exist_ok=True)

model_path = models_dir / "final_extra_trees_model.joblib"

joblib.dump(pipeline, model_path)

print("\nFinal model saved successfully!")
print(model_path)


# --------------------------------------------------
# 12. Save test predictions
# --------------------------------------------------

test_predictions = pd.DataFrame({
    "actual_price": y_test,
    "predicted_price": y_test_pred
})

predictions_path = output_dir / "final_extra_trees_test_predictions.csv"

test_predictions.to_csv(predictions_path, index=True)

print("\nTest predictions saved at:")
print(predictions_path)

print("\nFinal model training and evaluation completed!")
