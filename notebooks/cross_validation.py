
import sys
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import load_data, clean_data, prepare_features_target


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

print("\nLoading dataset...")

df = load_data()
df = clean_data(df)

X, y = prepare_features_target(df)

print("\nDataset shape:", X.shape)


# --------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

# Create price groups for stratification
price_bins = pd.qcut(
    y,
    q=5,
    labels=False,
    duplicates="drop"
)

# Combine city and price group
stratify_labels = (
    X["city"].astype(str)
    + "_"
    + price_bins.astype(str)
)

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=stratify_labels
)

# Prepare stratification labels for temporary data
temp_labels = stratify_labels.loc[X_temp.index]

# Second split: 15% validation, 15% test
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
# 4. CREATE PREPROCESSING PIPELINE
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
# 5. DEFINE MODELS
# --------------------------------------------------

models = {

    "Decision Tree": DecisionTreeRegressor(
        criterion="squared_error",
        max_depth=None,
        min_samples_split=20,
        min_samples_leaf=1,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        criterion="squared_error",
        max_features=1.0,
        min_samples_leaf=2,
        max_depth=30,
        random_state=42,
        n_jobs=-1
    )

}


# --------------------------------------------------
# 6. DEFINE K-FOLD CROSS-VALIDATION
# --------------------------------------------------

kfold = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nCross-Validation Configuration")
print("-" * 40)
print("Number of folds:", kfold.get_n_splits())
print("Shuffle:", kfold.shuffle)
print("Random state:", kfold.random_state)


# --------------------------------------------------
# 7. EVALUATE MODELS
# --------------------------------------------------

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}

all_results = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Evaluating: {model_name}")
    print("=" * 60)

    # Each fold receives a fresh copy of the pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    cv_results = cross_validate(
        estimator=pipeline,
        X=X_train,
        y=y_train,
        cv=kfold,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1
    )

    # Convert negative error scores into positive values
    train_mae = -cv_results["train_mae"]
    val_mae = -cv_results["test_mae"]

    train_rmse = -cv_results["train_rmse"]
    val_rmse = -cv_results["test_rmse"]

    train_r2 = cv_results["train_r2"]
    val_r2 = cv_results["test_r2"]

    print("\nIndividual Fold Results")
    print("-" * 60)

    for fold in range(5):

        print(f"\nFold {fold + 1}")

        print(f"Training MAE:   {train_mae[fold]:,.2f}")
        print(f"Validation MAE: {val_mae[fold]:,.2f}")

        print(f"Training RMSE:  {train_rmse[fold]:,.2f}")
        print(f"Validation RMSE:{val_rmse[fold]:,.2f}")

        print(f"Training R2:    {train_r2[fold]:.4f}")
        print(f"Validation R2:  {val_r2[fold]:.4f}")

    # Calculate mean and standard deviation
    result = {
        "Model": model_name,

        "Mean Train MAE": np.mean(train_mae),
        "Mean Validation MAE": np.mean(val_mae),
        "Std Validation MAE": np.std(val_mae),

        "Mean Train RMSE": np.mean(train_rmse),
        "Mean Validation RMSE": np.mean(val_rmse),
        "Std Validation RMSE": np.std(val_rmse),

        "Mean Train R2": np.mean(train_r2),
        "Mean Validation R2": np.mean(val_r2),
        "Std Validation R2": np.std(val_r2)
    }

    all_results.append(result)

    print("\nAverage Cross-Validation Performance")
    print("-" * 60)

    print(f"Mean Validation MAE:  {np.mean(val_mae):,.2f}")
    print(f"Mean Validation RMSE: {np.mean(val_rmse):,.2f}")
    print(f"Mean Validation R2:   {np.mean(val_r2):.4f}")

    print(f"Std Validation MAE:   {np.std(val_mae):,.2f}")
    print(f"Std Validation RMSE:  {np.std(val_rmse):,.2f}")
    print(f"Std Validation R2:    {np.std(val_r2):.4f}")


# --------------------------------------------------
# 8. COMPARE BOTH MODELS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

print("\n\nFINAL MODEL COMPARISON")
print("=" * 100)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:,.4f}"
    )
)


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

results_path = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "day22_cross_validation_results.csv"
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

print("\nCross-validation completed!")
print("The test set has not been used.")
