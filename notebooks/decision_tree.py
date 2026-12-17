
import pandas as pd
import numpy as np

from pathlib import Path
import sys
from itertools import product

from sklearn.compose import ColumnTransformer
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------
# Step 1: Project paths and imports
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import (
    load_data,
    clean_data,
    prepare_features_target,
    create_numerical_pipeline,
    create_categorical_pipeline
)


# --------------------------------
# Step 2: Define feature groups
# --------------------------------

numerical_features = [
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla'
]

categorical_features = [
    'property_type',
    'city',
    'location_grouped'
]


# --------------------------------
# Step 3: Load and prepare data
# --------------------------------

df = load_data()
clean_df = clean_data(df)

X, y = prepare_features_target(clean_df)


# --------------------------------
# Step 4: Create stratification groups
# --------------------------------

price_groups = pd.qcut(
    clean_df['price'],
    q=5,
    labels=False
)

strata = (
    clean_df['city'].astype(str)
    + '_'
    + price_groups.astype(str)
)


# --------------------------------
# Step 5: Split data
# 70% Training, 15% Validation, 15% Testing
# --------------------------------

X_train, X_temp, y_train, y_temp, strata_train, strata_temp = train_test_split(
    X,
    y,
    strata,
    test_size=0.30,
    random_state=42,
    stratify=strata
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=strata_temp
)


print("\nDataset Split")
print("-" * 45)

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# --------------------------------
# Step 6: Create preprocessor
# --------------------------------

preprocessor = ColumnTransformer([
    (
        'num',
        create_numerical_pipeline(),
        numerical_features
    ),
    (
        'cat',
        create_categorical_pipeline(),
        categorical_features
    )
])


# --------------------------------
# Step 7: Transform data
# --------------------------------

X_train_prepared = preprocessor.fit_transform(X_train)

X_val_prepared = preprocessor.transform(X_val)


print("\nPrepared Data Shapes")
print("-" * 45)

print("Training:", X_train_prepared.shape)
print("Validation:", X_val_prepared.shape)


# --------------------------------
# Step 8: Define hyperparameters
# --------------------------------

max_depth = None

min_samples_split = 20

min_samples_leaf_values = [1, 5, 10]


# --------------------------------
# OLD HYPERPARAMETER TUNING
# Keeping previous experiment for reference
# --------------------------------

# max_depth_values = [10, 20, 30, None]

# min_samples_split_values = [2, 10, 20]

# min_samples_leaf_values = [1, 5, 10]

# combinations = list(product(
#     max_depth_values,
#     min_samples_split_values,
#     min_samples_leaf_values
# ))


# --------------------------------
# Step 9: Focused leaf-size experiment
# --------------------------------

results = []

best_r2 = -np.inf
best_model = None
best_params = None

print("\nLeaf Size Experiment")
print("-" * 45)

print("Total combinations:", len(min_samples_leaf_values))


for min_samples_leaf in min_samples_leaf_values:

    model = DecisionTreeRegressor(
        criterion='squared_error',
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=42
    )

    # Train model
    model.fit(
        X_train_prepared,
        y_train
    )

    # Predictions
    train_pred = model.predict(X_train_prepared)

    val_pred = model.predict(X_val_prepared)

    # Training metrics
    train_mae = mean_absolute_error(y_train, train_pred)

    train_rmse = np.sqrt(
        mean_squared_error(y_train, train_pred)
    )

    train_r2 = r2_score(y_train, train_pred)

    # Validation metrics
    val_mae = mean_absolute_error(y_val, val_pred)

    val_rmse = np.sqrt(
        mean_squared_error(y_val, val_pred)
    )

    val_r2 = r2_score(y_val, val_pred)

    results.append({
        'max_depth': max_depth,
        'min_samples_split': min_samples_split,
        'min_samples_leaf': min_samples_leaf,
        'Train MAE': train_mae,
        'Validation MAE': val_mae,
        'Train RMSE': train_rmse,
        'Validation RMSE': val_rmse,
        'Train R2': train_r2,
        'Validation R2': val_r2,
        'Depth': model.get_depth(),
        'Leaves': model.get_n_leaves()
    })

    # Select best model using validation R2
    if val_r2 > best_r2:

        best_r2 = val_r2

        best_model = model

        best_params = {
            'max_depth': max_depth,
            'min_samples_split': min_samples_split,
            'min_samples_leaf': min_samples_leaf
        }


# --------------------------------
# Step 10: Display experiment results
# --------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='Validation R2',
    ascending=False
).reset_index(drop=True)

print("\nLeaf Size Experiment Results")
print("-" * 100)

print(results_df.to_string(index=False))


# --------------------------------
# Step 11: Best hyperparameters
# --------------------------------

print("\nBest Hyperparameters")
print("-" * 45)

print(best_params)

print(f"Best Validation R2: {best_r2:.4f}")


# --------------------------------
# Step 12: Save experiment results
# --------------------------------

results_df.to_csv(
    PROJECT_ROOT / "data" / "processed" / "decision_tree_leaf_experiment.csv",
    index=False
)

print("\nExperiment results saved successfully!")


# --------------------------------
# Step 13: Compare best model
# Training vs Validation
# --------------------------------

train_pred = best_model.predict(X_train_prepared)

val_pred = best_model.predict(X_val_prepared)


def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual, predicted)

    print(f"\n{name}")
    print("-" * 45)

    print(f"MAE:  {mae:,.2f}")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R2:   {r2:.4f}")


evaluate_model(
    "Best Decision Tree - Training Performance",
    y_train,
    train_pred
)

evaluate_model(
    "Best Decision Tree - Validation Performance",
    y_val,
    val_pred
)


print("\nBest Tree Information")
print("-" * 45)

print("Maximum Depth:", best_model.get_depth())

print("Number of Leaves:", best_model.get_n_leaves())


# --------------------------------
# Step 14: Retrain using train + validation
# --------------------------------

X_train_val = pd.concat([
    X_train,
    X_val
])

y_train_val = np.concatenate([
    np.asarray(y_train),
    np.asarray(y_val)
])


final_preprocessor = ColumnTransformer([
    (
        'num',
        create_numerical_pipeline(),
        numerical_features
    ),
    (
        'cat',
        create_categorical_pipeline(),
        categorical_features
    )
])


X_train_val_prepared = final_preprocessor.fit_transform(
    X_train_val
)

X_test_prepared = final_preprocessor.transform(
    X_test
)


# --------------------------------
# Step 15: Train final model
# --------------------------------

final_model = DecisionTreeRegressor(
    criterion='squared_error',
    **best_params,
    random_state=42
)

final_model.fit(
    X_train_val_prepared,
    y_train_val
)


# --------------------------------
# Step 16: Final test evaluation
# --------------------------------

test_pred = final_model.predict(X_test_prepared)

evaluate_model(
    "Final Tuned Decision Tree - Test Performance",
    y_test,
    test_pred
)


# --------------------------------
# Step 17: Save test predictions
# --------------------------------

error_df = X_test.copy()

error_df['Actual Price'] = np.asarray(y_test)

error_df['Predicted Price'] = test_pred

error_df['Absolute Error'] = np.abs(
    error_df['Actual Price'] - error_df['Predicted Price']
)

error_df['Percentage Error'] = (
    error_df['Absolute Error']
    / error_df['Actual Price']
) * 100


error_df.to_csv(
    PROJECT_ROOT / "data" / "processed" / "decision_tree_leaf_test_predictions.csv",
    index=True
)

print("\nTest predictions saved successfully!")


# --------------------------------
# Step 18: Final model information
# --------------------------------

print("\nFinal Model Information")
print("-" * 45)

print("Estimator: DecisionTreeRegressor")

print("Best Parameters:", best_params)

print("Maximum Depth:", final_model.get_depth())

print("Number of Leaves:", final_model.get_n_leaves())

print("Training Samples:", len(X_train_val))

print("Testing Samples:", len(X_test))
