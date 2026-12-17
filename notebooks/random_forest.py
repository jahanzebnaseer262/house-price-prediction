
import sys
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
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
    prepare_features_target,
    get_feature_types,
    create_preprocessor
)


# --------------------------------------------------
# 2. LOAD AND CLEAN DATA
# --------------------------------------------------

df = load_data()
clean_df = clean_data(df)


# --------------------------------------------------
# 3. PREPARE FEATURES AND TARGET
# --------------------------------------------------

X, y = prepare_features_target(clean_df)

print("\nFeatures:", X.shape)
print("Target:", y.shape)


# --------------------------------------------------
# 4. CREATE STRATIFICATION GROUPS
# --------------------------------------------------

price_categories = pd.qcut(
    y,
    q=5,
    labels=False,
    duplicates="drop"
)

combined_strata = (
    clean_df["city"].astype(str)
    + "_"
    + price_categories.astype(str)
)


# --------------------------------------------------
# 5. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

(
    X_train_val,
    X_test,
    y_train_val,
    y_test,
    strata_train_val,
    strata_test
) = train_test_split(
    X,
    y,
    combined_strata,
    test_size=0.15,
    random_state=42,
    stratify=combined_strata
)

(
    X_train,
    X_val,
    y_train,
    y_val
) = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.1765,
    random_state=42,
    stratify=strata_train_val
)


print("\nData Split Results")
print("-" * 45)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------------------------
# 6. CREATE PREPROCESSOR
# --------------------------------------------------

numerical_features, categorical_features = get_feature_types()

preprocessor = create_preprocessor(
    numerical_features,
    categorical_features
)


# --------------------------------------------------
# 7. TRANSFORM DATA
# --------------------------------------------------

X_train_prepared = preprocessor.fit_transform(X_train)

X_val_prepared = preprocessor.transform(X_val)

# Test set remains reserved for final evaluation.


print("\nPrepared Data Shapes")
print("-" * 45)

print("Training:", X_train_prepared.shape)
print("Validation:", X_val_prepared.shape)


# --------------------------------------------------
# 8. CREATE RANDOM FOREST MODEL
# --------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    criterion="squared_error",
    max_features=1.0,
    min_samples_leaf=2,
    max_depth=30,
    random_state=42,
    n_jobs=-1
)


# --------------------------------------------------
# 9. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Random Forest...")
print("-" * 45)

model.fit(
    X_train_prepared,
    y_train
)


# --------------------------------------------------
# 10. MAKE PREDICTIONS
# --------------------------------------------------

y_train_pred = model.predict(X_train_prepared)

y_val_pred = model.predict(X_val_prepared)


# --------------------------------------------------
# 11. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_true, y_pred)

    return mae, mse, rmse, r2


# --------------------------------------------------
# 12. EVALUATE TRAINING PERFORMANCE
# --------------------------------------------------

train_mae, train_mse, train_rmse, train_r2 = evaluate_model(
    y_train,
    y_train_pred
)

print("\nRandom Forest - Training Performance")
print("-" * 50)

print(f"MAE:  {train_mae:,.2f}")
print(f"MSE:  {train_mse:,.2f}")
print(f"RMSE: {train_rmse:,.2f}")
print(f"R2:   {train_r2:.4f}")


# --------------------------------------------------
# 13. EVALUATE VALIDATION PERFORMANCE
# --------------------------------------------------

val_mae, val_mse, val_rmse, val_r2 = evaluate_model(
    y_val,
    y_val_pred
)

print("\nRandom Forest - Validation Performance")
print("-" * 50)

print(f"MAE:  {val_mae:,.2f}")
print(f"MSE:  {val_mse:,.2f}")
print(f"RMSE: {val_rmse:,.2f}")
print(f"R2:   {val_r2:.4f}")


# --------------------------------------------------
# 14. TREE INFORMATION
# --------------------------------------------------

tree_depths = [
    tree.get_depth()
    for tree in model.estimators_
]

avg_depth = np.mean(tree_depths)

avg_leaves = np.mean([
    tree.get_n_leaves()
    for tree in model.estimators_
])

print("\nRandom Forest Tree Information")
print("-" * 50)

print("Number of Trees:", len(model.estimators_))
print("Average Tree Depth:", round(avg_depth, 2))
print("Average Number of Leaves:", round(avg_leaves, 2))


# --------------------------------------------------
# 15. OVERFITTING CHECK
# --------------------------------------------------

print("\nOverfitting Analysis")
print("-" * 50)

print(
    "Training R2:",
    round(train_r2, 4)
)

print(
    "Validation R2:",
    round(val_r2, 4)
)

print(
    "R2 Difference:",
    round(train_r2 - val_r2, 4)
)


# --------------------------------------------------
# 16. FINAL STATUS
# --------------------------------------------------

print("\nFinal Model Configuration")
print("-" * 50)

print("n_estimators: 100")
print("max_features: 1.0")
print("min_samples_leaf: 2")
print("max_depth: 30")

print("\nTest set remains reserved for final evaluation.")
