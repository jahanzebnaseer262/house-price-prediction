
import sys
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    KFold,
    RandomizedSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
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
# 2. LOAD DATA
# --------------------------------------------------

print("Loading dataset...")

df = load_data()
df = clean_data(df)

X, y = prepare_features_target(df)


# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

price_bins = pd.qcut(
    y,
    q=5,
    labels=False,
    duplicates="drop"
)

stratify_labels = (
    X["city"].astype(str)
    + "_"
    + price_bins.astype(str)
)

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=stratify_labels
)

temp_labels = stratify_labels.loc[X_temp.index]

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

print("\nDataset Split")
print("-" * 40)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------------------------
# 4. PREPROCESSING PIPELINE
# --------------------------------------------------

numerical_features = [
    "latitude",
    "longitude",
    "bedrooms",
    "baths",
    "area_in_marla"
]

categorical_features = [
    "property_type",
    "city",
    "location_grouped"
]

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        )
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)


# --------------------------------------------------
# 5. CREATE RANDOM FOREST PIPELINE
# --------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        (
            "model",
            RandomForestRegressor(
                criterion="squared_error",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


# --------------------------------------------------
# 6. DEFINE HYPERPARAMETER DISTRIBUTIONS
# --------------------------------------------------

param_distributions = {

    "model__n_estimators": [100, 200, 300],

    "model__max_depth": [20, 30, 40, None],

    "model__min_samples_leaf": [1, 2, 5, 10],

    "model__max_features": [1.0, 0.7, 0.5, "sqrt"]

}

# Calculate total possible combinations

total_combinations = (
    len(param_distributions["model__n_estimators"])
    * len(param_distributions["model__max_depth"])
    * len(param_distributions["model__min_samples_leaf"])
    * len(param_distributions["model__max_features"])
)

print("\nHyperparameter Search Space")
print("-" * 40)

print("Total possible combinations:", total_combinations)


# --------------------------------------------------
# 7. DEFINE K-FOLD CROSS-VALIDATION
# --------------------------------------------------

kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# --------------------------------------------------
# 8. CREATE RANDOMIZED SEARCH
# --------------------------------------------------

n_iter = 15

random_search = RandomizedSearchCV(
    estimator=pipeline,

    param_distributions=param_distributions,

    n_iter=n_iter,

    cv=kfold,

    scoring="r2",

    n_jobs=1,

    verbose=2,

    random_state=42,

    return_train_score=True,

    refit=True
)

print("\nRandomized Search Configuration")
print("-" * 40)

print("Selected combinations:", n_iter)
print("CV folds:", kfold.get_n_splits())
print("Total model fits:", n_iter * kfold.get_n_splits())


# --------------------------------------------------
# 9. FIT RANDOMIZED SEARCH
# --------------------------------------------------

print("\nStarting RandomizedSearchCV...")

random_search.fit(
    X_train,
    y_train
)

print("\nRandomized Search Completed!")


# --------------------------------------------------
# 10. DISPLAY BEST RESULTS
# --------------------------------------------------

print("\nBest Hyperparameters")
print("-" * 50)

print(random_search.best_params_)

print("\nBest Mean Cross-Validation R2:")
print(random_search.best_score_)


# --------------------------------------------------
# 11. VALIDATION EVALUATION
# --------------------------------------------------

best_model = random_search.best_estimator_

val_predictions = best_model.predict(X_val)

val_mae = mean_absolute_error(
    y_val,
    val_predictions
)

val_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        val_predictions
    )
)

val_r2 = r2_score(
    y_val,
    val_predictions
)

print("\nValidation Performance")
print("-" * 50)

print(f"MAE:  {val_mae:,.2f}")
print(f"RMSE: {val_rmse:,.2f}")
print(f"R2:   {val_r2:.4f}")


# --------------------------------------------------
# 12. SAVE RANDOMIZED SEARCH RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(
    random_search.cv_results_
)

results_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "day23_randomized_search_results.csv"
)

results_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    results_path,
    index=False
)

print("\nResults saved to:")
print(results_path)

print("\nTest set has NOT been used.")
