
import pandas as pd
import numpy as np

from pathlib import Path
import sys

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant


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

polynomial_features = [
    'bedrooms',
    'baths',
    'area_in_marla'
]

regular_numerical_features = [
    'latitude',
    'longitude'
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

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)


# --------------------------------
# Step 6: Create polynomial pipeline
# --------------------------------

polynomial_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),

    ('scaler', MinMaxScaler()),

    ('poly', PolynomialFeatures(
        degree=4,
        include_bias=False
    ))
])


# --------------------------------
# Step 7: Calculate VIF
# --------------------------------

X_poly = polynomial_pipeline.fit_transform(
    X_train[polynomial_features]
)

poly_transformer = polynomial_pipeline.named_steps['poly']

poly_feature_names = poly_transformer.get_feature_names_out(
    polynomial_features
)

print("\nTotal Polynomial Features:", len(poly_feature_names))

X_vif = pd.DataFrame(
    X_poly,
    columns=poly_feature_names
)

X_vif = add_constant(X_vif)

vif_data = pd.DataFrame()

vif_data['Feature'] = X_vif.columns[1:]

vif_data['VIF'] = [
    variance_inflation_factor(X_vif.values, i)
    for i in range(1, X_vif.shape[1])
]

vif_data = vif_data.sort_values(
    by='VIF',
    ascending=False
)

print("\nPolynomial Feature VIF Results:")
print(vif_data.to_string(index=False))


# --------------------------------
# Step 8: Create preprocessor
# Degree 4, all polynomial features
# --------------------------------

def create_preprocessor():

    polynomial_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),

        ('scaler', MinMaxScaler()),

        ('poly', PolynomialFeatures(
            degree=4,
            include_bias=False
        ))
    ])

    return ColumnTransformer([
        ('poly', polynomial_pipeline, polynomial_features),

        ('num', create_numerical_pipeline(), regular_numerical_features),

        ('cat', create_categorical_pipeline(), categorical_features)
    ])


# --------------------------------
# Step 9: Train baseline model
# All 34 polynomial features
# --------------------------------

baseline_preprocessor = create_preprocessor()

X_train_prepared = baseline_preprocessor.fit_transform(X_train)

X_val_prepared = baseline_preprocessor.transform(X_val)

baseline_model = LinearRegression()

baseline_model.fit(
    X_train_prepared,
    y_train
)

baseline_train_pred = baseline_model.predict(X_train_prepared)

baseline_val_pred = baseline_model.predict(X_val_prepared)

baseline_train_r2 = r2_score(
    y_train,
    baseline_train_pred
)

baseline_val_r2 = r2_score(
    y_val,
    baseline_val_pred
)

baseline_val_mae = mean_absolute_error(
    y_val,
    baseline_val_pred
)

baseline_val_rmse = np.sqrt(
    mean_squared_error(y_val, baseline_val_pred)
)

print("\nDegree 4 Polynomial Regression:")
print(f"Training R2: {baseline_train_r2:.4f}")
print(f"Validation R2: {baseline_val_r2:.4f}")
print(f"Validation MAE: {baseline_val_mae:,.2f}")
print(f"Validation RMSE: {baseline_val_rmse:,.2f}")


# --------------------------------
# Step 10: Lasso feature selection
# COMMENTED OUT - KEEP FOR FUTURE REFERENCE
# --------------------------------

# def create_preprocessor(alpha=None):
#
#     poly_steps = [
#         ('imputer', SimpleImputer(strategy='median')),
#
#         ('scaler', MinMaxScaler()),
#
#         ('poly', PolynomialFeatures(
#             degree=4,
#             include_bias=False
#         ))
#     ]
#
#     # Add Lasso feature selection when alpha is supplied
#     if alpha is not None:
#
#         poly_steps.append(
#             ('feature_selection', SelectFromModel(
#                 estimator=Lasso(
#                     alpha=alpha,
#                     max_iter=20000
#                 ),
#                 threshold=1e-8
#             ))
#         )
#
#     polynomial_pipeline = Pipeline(poly_steps)
#
#     return ColumnTransformer([
#         ('poly', polynomial_pipeline, polynomial_features),
#
#         ('num', create_numerical_pipeline(), regular_numerical_features),
#
#         ('cat', create_categorical_pipeline(), categorical_features)
#     ])
#
#
# alphas = [
#     1_000,
#     10_000,
#     100_000,
#     1_000_000,
#     10_000_000
# ]
#
# selection_results = []
#
# best_alpha = None
# best_val_r2 = float("-inf")
#
# for alpha in alphas:
#
#     print(f"\nTesting Lasso alpha: {alpha}")
#
#     selector_preprocessor = create_preprocessor(alpha=alpha)
#
#     X_train_selected = selector_preprocessor.fit_transform(
#         X_train,
#         y_train
#     )
#
#     X_val_selected = selector_preprocessor.transform(X_val)
#
#     fitted_poly_pipeline = selector_preprocessor.named_transformers_['poly']
#
#     selector = fitted_poly_pipeline.named_steps['feature_selection']
#
#     selected_mask = selector.get_support()
#
#     selected_features = poly_feature_names[selected_mask]
#
#     print("\nSelected features:")
#     print(selected_features)
#
#     selected_count = len(selected_features)
#
#     print("Selected polynomial features:", selected_count)
#
#     if selected_count == 0:
#         print("No polynomial features selected. Skipping this alpha.")
#         continue
#
#     selected_model = LinearRegression()
#
#     selected_model.fit(
#         X_train_selected,
#         y_train
#     )
#
#     train_pred = selected_model.predict(X_train_selected)
#
#     val_pred = selected_model.predict(X_val_selected)
#
#     train_r2 = r2_score(y_train, train_pred)
#
#     val_r2 = r2_score(y_val, val_pred)
#
#     val_mae = mean_absolute_error(y_val, val_pred)
#
#     val_rmse = np.sqrt(
#         mean_squared_error(y_val, val_pred)
#     )
#
#     selection_results.append({
#         'Alpha': alpha,
#         'Selected Features': selected_count,
#         'Training R2': train_r2,
#         'Validation R2': val_r2,
#         'Validation MAE': val_mae,
#         'Validation RMSE': val_rmse
#     })
#
#     print(f"Training R2: {train_r2:.4f}")
#     print(f"Validation R2: {val_r2:.4f}")
#     print(f"Validation MAE: {val_mae:,.2f}")
#     print(f"Validation RMSE: {val_rmse:,.2f}")
#
#     if val_r2 > best_val_r2:
#
#         best_val_r2 = val_r2
#         best_alpha = alpha
#
#
# results_df = pd.DataFrame(selection_results)
#
# print("\nLasso Feature Selection Comparison:")
# print(results_df.to_string(index=False))
#
# if best_alpha is None:
#     raise ValueError(
#         "No polynomial features were selected for any tested alpha."
#     )
#
# print("\nBest Lasso Alpha:", best_alpha)
# print(f"Best Validation R2: {best_val_r2:.4f}")


# --------------------------------
# Step 11: Combine training + validation
# --------------------------------

X_train_val = pd.concat([
    X_train,
    X_val
])

y_train_val = np.concatenate([
    np.asarray(y_train),
    np.asarray(y_val)
])

print("\nCombined training shape:", X_train_val.shape)


# --------------------------------
# Step 12: Train final degree-4 model
# --------------------------------

final_preprocessor = create_preprocessor()

X_train_val_prepared = final_preprocessor.fit_transform(
    X_train_val
)

X_test_prepared = final_preprocessor.transform(
    X_test
)

final_model = LinearRegression()

final_model.fit(
    X_train_val_prepared,
    y_train_val
)

test_pred = final_model.predict(
    X_test_prepared
)


# --------------------------------
# Step 13: Evaluation function
# --------------------------------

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


# --------------------------------
# Step 14: Final test evaluation
# --------------------------------

evaluate_model(
    "Final Degree-4 Polynomial Regression",
    y_test,
    test_pred
)


# --------------------------------
# Step 15: Save test predictions and errors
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
    PROJECT_ROOT / "data" / "processed" / "polynomial_test_predictions.csv",
    index=True
)

print("\nPolynomial model test predictions saved successfully!")


# --------------------------------
# Step 16: Final model information
# --------------------------------

print("\nFinal Model Information")
print("-" * 45)
print("Estimator: LinearRegression")
print("Polynomial Degree: 4")
print("Polynomial Features:", len(poly_feature_names))
print("Training Samples:", len(X_train_val))
print("Testing Samples:", len(X_test))
