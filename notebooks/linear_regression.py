import pandas as pd
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
from libpysal.weights import KNN
from esda.moran import Moran
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

# Import preprocessing functions
from preprocess import (
    load_data,
    clean_data,
    prepare_features_target,
    split_data,
    get_feature_types,
    create_preprocessor,
    transform_data,
    create_numerical_pipeline,
    create_categorical_pipeline
)

# Step 1: Load and clean data
df = load_data()
clean_df = clean_data(df)

# Step 2: Prepare features and target
X, y = prepare_features_target(clean_df)

# Step 3: Split data
X_train, X_test, y_train, y_test = split_data(
    X, y, clean_df
)

# Step 4: Create preprocessing pipeline
numerical_features, categorical_features = get_feature_types()

preprocessor = create_preprocessor(
    numerical_features,
    categorical_features
)

# Step 5: Transform data
X_train_prepared, X_test_prepared = transform_data(
    preprocessor,
    X_train,
    X_test
)

# Step 6: Create Linear Regression model
model = LinearRegression()

# Step 7: Train the model
model.fit(X_train_prepared, y_train)

print("\nLinear Regression model trained successfully!")

# Step 8: Make predictions
y_pred = model.predict(X_test_prepared)

# print("\nFirst 10 actual prices:")
# print(y_test.iloc[:10].to_numpy())

# print("\nFirst 10 predicted prices:")
# print(y_pred[:10])

# print("\nNumber of predictions:", len(y_pred))
# Calculate evaluation metrics

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

# print("\nModel Evaluation:")
# print("MAE:", mae)
# print("MSE:", mse)
# print("RMSE:", rmse)
# print("R2 Score:", r2)

# Calculate absolute prediction errors
errors = np.abs(y_test.to_numpy() - y_pred)

# Find indices of 10 largest errors
largest_error_indices = np.argsort(errors)[-10:][::-1]

# Display actual and predicted prices
print("\nTop 10 Largest Prediction Errors:")

# for i in largest_error_indices:

#     # Get original DataFrame index
#     row_index = X_test.index[i]

#     # Retrieve original property record
#     property_data = clean_df.loc[row_index]

#     print(f"\nOriginal Index: {row_index}")
#     print("Actual Price:", f"{property_data['price']:,.0f}")
#     print("Property Type:", property_data['property_type'])
#     print("City:", property_data['city'])
#     print("Location:", property_data['location'])
#     print("Bedrooms:", property_data['bedrooms'])
#     print("Baths:", property_data['baths'])
#     print("Area (Marla):", property_data['area_in_marla'])
#     print("Listing URL:", property_data['page_url'])

# Investigate high-price properties

# price_ranges = [100_000_000, 500_000_000, 1_000_000_000]

# print("\nHigh-Price Property Analysis:")

# for price in price_ranges:

#     count = (clean_df['price'] > price).sum()

#     percentage = (count / len(clean_df)) * 100

#     print(
#         f"Properties above {price:,.0f} PKR: "
#         f"{count:,} ({percentage:.2f}%)"
#     )
# log_price = np.log1p(clean_df['price'])

# print("Original Skewness:", clean_df['price'].skew())
# print("Log Transformed Skewness:", log_price.skew())

# Experiment 2: Linear Regression with Log-Transformed Target

# Transform training target
y_train_log = np.log1p(y_train)

# Create and train a new model
log_model = LinearRegression()
log_model.fit(X_train_prepared, y_train_log)

# Predict log-transformed prices
y_pred_log = log_model.predict(X_test_prepared)

# Convert predictions back to original PKR scale
y_pred_log_original = np.expm1(y_pred_log)

print("\nLog-Transformed Linear Regression trained successfully!")
# Evaluate log-transformed model

log_mae = mean_absolute_error(y_test, y_pred_log_original)

log_mse = mean_squared_error(y_test, y_pred_log_original)

log_rmse = np.sqrt(log_mse)

log_r2 = r2_score(y_test, y_pred_log_original)

# print("\nLog-Transformed Model Evaluation:")
# print("MAE:", log_mae)
# print("MSE:", log_mse)
# print("RMSE:", log_rmse)
# print("R2 Score:", log_r2)

# print("\nModel Comparison:")

# print(f"{'Metric':<10} {'Original Model':>20} {'Log Model':>20}")

# print("-" * 52)

# print(f"{'MAE':<10} {mae:>20,.2f} {log_mae:>20,.2f}")

# print(f"{'RMSE':<10} {rmse:>20,.2f} {log_rmse:>20,.2f}")

# print(f"{'R2':<10} {r2:>20.4f} {log_r2:>20.4f}")

# Error analysis for log-transformed model

# errors_log = np.abs(
#     y_test.to_numpy() - y_pred_log_original
# )
# largest_error_indices_log = np.argsort(errors_log)[-10:][::-1]

# print("\nTop 10 Largest Prediction Errors (Log Model):")

# for i in largest_error_indices_log:
#     print(
#         f"Actual: {y_test.iloc[i]:,.0f} | "
#         f"Predicted: {y_pred_log_original[i]:,.0f} | "
#         f"Error: {errors_log[i]:,.0f}"
#     )

# print("\nTop 10 Properties (Log Model):")

# for i in largest_error_indices_log:

#     row_index = X_test.index[i]
#     property_data = clean_df.loc[row_index]

#     print("\n" + "-" * 60)
#     print("DataFrame Index:", row_index)
#     print("Property Type:", property_data["property_type"])
#     print("City:", property_data["city"])
#     print("Location:", property_data["location"])
#     print("Bedrooms:", property_data["bedrooms"])
#     print("Bathrooms:", property_data["baths"])
#     print("Area (Marla):", property_data["area_in_marla"])
#     print("Actual Price:", f"{y_test.iloc[i]:,.0f}")
#     print("Predicted Price:", f"{y_pred_log_original[i]:,.0f}")
#     print("Absolute Error:", f"{errors_log[i]:,.0f}")
#     print("URL:", property_data["page_url"])

# Divide actual house prices into groups

price_bins = [0, 10_000_000, 50_000_000, 100_000_000, np.inf]

price_labels = ["Low", "Medium", "High", "Luxury"]

price_groups = pd.cut(
    y_test,
    bins=price_bins,
    labels=price_labels,
    right=False
)

# print("\nMAE by Property Price Group:")

# for group in price_labels:

#     mask = (price_groups == group)

#     actual_prices = y_test[mask]

#     predicted_prices = y_pred_log_original[mask]

#     group_mae = mean_absolute_error(
#         actual_prices,
#         predicted_prices
#     )

#     print(
#         f"{group:<10} | "
#         f"Properties: {mask.sum():>5} | "
#         f"MAE: {group_mae:>15,.2f} PKR"
#     )

# print("\nMAPE by Property Price Group:")

# for group in price_labels:

#     mask = (price_groups == group)

#     actual_prices = y_test[mask]

#     predicted_prices = y_pred_log_original[mask]

#     group_mape = mean_absolute_percentage_error(
#         actual_prices,
#         predicted_prices
#     ) * 100

#     print(
#         f"{group:<10} | "
#         f"MAPE: {group_mape:>10.2f}%"
#     )

# Inspect actual prices in the Low group

# low_mask = price_groups == "Low"

# low_actual_prices = y_test[low_mask]

# print("Minimum actual price:", low_actual_prices.min())

# print("Maximum actual price:", low_actual_prices.max())

# print("Number of prices below 100,000 PKR:",
#       (low_actual_prices < 100_000).sum())

# print("Number of prices below 1,000,000 PKR:",
#       (low_actual_prices < 1_000_000).sum())

# Investigate properties with zero actual prices

zero_price_mask = y_test == 0

zero_price_indices = y_test[zero_price_mask].index

print("Number of zero-price properties:", len(zero_price_indices))

# for idx in zero_price_indices:

#     property_data = clean_df.loc[idx]

#     print("\n" + "-" * 50)
#     print("Index:", idx)
#     print("Property Type:", property_data["property_type"])
#     print("City:", property_data["city"])
#     print("Location:", property_data["location"])
#     print("Area:", property_data["area_in_marla"])
#     print("URL:", property_data["page_url"])

# Check invalid target values in the complete cleaned dataset

# invalid_prices = clean_df[clean_df["price"] <= 0]

# print("Invalid price records:", len(invalid_prices))

# print("\nProperty types:")
# print(invalid_prices["property_type"].value_counts())

# print("\nCities:")
# print(invalid_prices["city"].value_counts())

# Original model evaluation
original_mae = mean_absolute_error(y_test, y_pred)
original_mse = mean_squared_error(y_test, y_pred)
original_rmse = np.sqrt(original_mse)
original_r2 = r2_score(y_test, y_pred)

print("\nOriginal Linear Regression Evaluation:")
print(f"MAE: {original_mae:,.2f}")
print(f"MSE: {original_mse:,.2f}")
print(f"RMSE: {original_rmse:,.2f}")
print(f"R2 Score: {original_r2:.4f}")


# Convert predictions back to original price scale
# y_pred_log_original = np.expm1(y_pred_log)

# # Log model evaluation
# log_mae = mean_absolute_error(y_test, y_pred_log_original)
# log_mse = mean_squared_error(y_test, y_pred_log_original)
# log_rmse = np.sqrt(log_mse)
# log_r2 = r2_score(y_test, y_pred_log_original)

# print("\nLog-Transformed Linear Regression Evaluation:")
# print(f"MAE: {log_mae:,.2f}")
# print(f"MSE: {log_mse:,.2f}")
# print(f"RMSE: {log_rmse:,.2f}")
# print(f"R2 Score: {log_r2:.4f}")



# Calculate residuals
# residuals = y_test.to_numpy() - y_pred_log_original

# # Calculate mean and median residual
# mean_residual = np.mean(residuals)
# median_residual = np.median(residuals)

# # Count overpredictions and underpredictions
# overpredictions = np.sum(residuals < 0)
# underpredictions = np.sum(residuals > 0)
# exact_predictions = np.sum(residuals == 0)

# # Display results
# print("\nLog Model Residual Analysis:")

# print(f"Mean Residual: {mean_residual:,.2f} PKR")
# print(f"Median Residual: {median_residual:,.2f} PKR")

# print(f"Overpredictions: {overpredictions:,}")
# print(f"Underpredictions: {underpredictions:,}")
# print(f"Exact Predictions: {exact_predictions:,}")

# print(f"Total Predictions: {len(residuals):,}")


# # Find 10 largest positive residuals
# largest_positive = np.argsort(residuals)[-10:][::-1]

# # Find 10 largest negative residuals
# largest_negative = np.argsort(residuals)[:10]

# print("\n10 Largest Positive Residuals (Underpredictions):")

# for i in largest_positive:
#     print(
#         f"Actual: {y_test.iloc[i]:,.0f} | "
#         f"Predicted: {y_pred_log_original[i]:,.0f} | "
#         f"Residual: {residuals[i]:,.0f}"
#     )

# print("\n10 Largest Negative Residuals (Overpredictions):")

# for i in largest_negative:
#     print(
#         f"Actual: {y_test.iloc[i]:,.0f} | "
#         f"Predicted: {y_pred_log_original[i]:,.0f} | "
#         f"Residual: {residuals[i]:,.0f}"
#     )


# print("\nTraining Price Distribution:")
# print(y_train.describe())

# print("\nTesting Price Distribution:")
# print(y_test.describe())

# print("\nTraining Price Percentiles:")
# print(y_train.quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99]))

# print("\nTesting Price Percentiles:")
# print(y_test.quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99]))

# price_bins = [0, 10_000_000, 50_000_000, 100_000_000, np.inf]

# price_labels = [
#     "Low",
#     "Medium",
#     "High",
#     "Luxury"
# ]

# # Categorize training prices
# train_groups = pd.cut(
#     y_train,
#     bins=price_bins,
#     labels=price_labels,
#     right=False
# )

# # Categorize testing prices
# test_groups = pd.cut(
#     y_test,
#     bins=price_bins,
#     labels=price_labels,
#     right=False
# )

# # Calculate counts
# train_counts = train_groups.value_counts().reindex(price_labels)
# test_counts = test_groups.value_counts().reindex(price_labels)

# # Calculate percentages
# train_percentages = (
#     train_counts / len(y_train)
# ) * 100

# test_percentages = (
#     test_counts / len(y_test)
# ) * 100

# # Create comparison table
# distribution_comparison = pd.DataFrame({
#     "Training Count": train_counts,
#     "Training Percentage": train_percentages,
#     "Testing Count": test_counts,
#     "Testing Percentage": test_percentages
# })

# print("\nPrice Group Distribution Comparison:")
# print(distribution_comparison.round(2))
price_bins = [0, 10_000_000, 50_000_000, 100_000_000, np.inf]

price_labels = [
    "Low",
    "Medium",
    "High",
    "Luxury"
]

# Categorize actual test prices
price_groups = pd.cut(
    y_test,
    bins=price_bins,
    labels=price_labels,
    right=False
)

# Create results dictionary
results = {}

for group in price_labels:

    # Select properties belonging to this group
    mask = price_groups == group

    # Actual prices
    actual_prices = y_test[mask]

    # Predictions from original model
    original_predictions = y_pred[mask.to_numpy()]

    # Predictions from log model
    log_predictions = y_pred_log_original[mask.to_numpy()]

    # Calculate MAE
    original_mae_group = mean_absolute_error(
        actual_prices,
        original_predictions
    )

    log_mae_group = mean_absolute_error(
        actual_prices,
        log_predictions
    )

    # Store results
    results[group] = {
        "Properties": len(actual_prices),
        "Original Model MAE": original_mae_group,
        "Log Model MAE": log_mae_group
    }

# Convert results into DataFrame
mae_comparison = pd.DataFrame(results).T

# print("\nMAE Comparison by Property Price Group:")
# print(mae_comparison.to_string(
#     formatters={
#         "Original Model MAE": "{:,.2f}".format,
#         "Log Model MAE": "{:,.2f}".format
#     }
# ))
# 1. Calculate residuals
residuals = y_test.to_numpy() - y_pred_log_original

# 2. Create scatter plot
# plt.figure(figsize=(10, 6))

# plt.scatter(
#     y_pred_log_original,
#     residuals,
#     alpha=0.3
# )

# # 3. Add horizontal reference line at zero
# plt.axhline(y=0, color='red', linestyle='--')

# # 4. Add labels and title
# plt.xlabel("Predicted Property Prices (PKR)")
# plt.ylabel("Residuals (PKR)")
# plt.title("Residuals vs Predicted Values")

# plt.show()

# Focus on predictions below 100 million PKR
# mask = y_pred_log_original < 100_000_000

# plt.figure(figsize=(10, 6))

# plt.scatter(
#     y_pred_log_original[mask],
#     residuals[mask],
#     alpha=0.3
# )

# plt.axhline(y=0, color='red', linestyle='--')

# plt.xlabel("Predicted Property Prices (PKR)")
# plt.ylabel("Residuals (PKR)")
# plt.title("Residual Plot - Predictions Below 100 Million")
# plt.ylim(-20_000_000, 20_000_000)

# plt.show()

# plt.figure(figsize=(10, 6))

# plt.hist(residuals, bins=50)

# plt.xlabel("Residuals (PKR)")
# plt.ylabel("Frequency")
# plt.title("Distribution of Residuals")
# plt.ylim(-20_000_000, 20_000_000)

# plt.show()

# # Q-Q Plot
# plt.figure(figsize=(8, 6))

# stats.probplot(residuals, dist="norm", plot=plt)

# plt.title("Q-Q Plot of Residuals")

# plt.show()

# STEP 1: Prepare numerical features
numerical_features = [
    'latitude',
    'longitude',
    'bedrooms',
    'baths',
    'area_in_marla'
]

# X_train_numerical = X_train[numerical_features]

# numerical_pipeline = create_numerical_pipeline()

# X_train_numerical_prepared = numerical_pipeline.fit_transform(
#     X_train_numerical
# )

# print("Shape:", X_train_numerical_prepared.shape)


# # STEP 2: Calculate VIF
# vif_data = pd.DataFrame()

# vif_data['Feature'] = numerical_features

# vif_data['VIF'] = [
#     variance_inflation_factor(
#         X_train_numerical_prepared,
#         i
#     )
#     for i in range(len(numerical_features))
# ]

# print("\nVIF Results:")
# print(vif_data.sort_values('VIF', ascending=False))

# Create residual analysis DataFrame
residual_df = pd.DataFrame({
    'latitude': X_test['latitude'],
    'longitude': X_test['longitude'],
    'residual': residuals
})

# Remove records with missing coordinates
residual_df = residual_df.dropna(
    subset=['latitude', 'longitude']
)

print("\nSpatial Residual Data:")
print(residual_df.head())

print("\nShape:", residual_df.shape)



# plt.figure(figsize=(10, 7))

# scatter = plt.scatter(
#     residual_df['longitude'],
#     residual_df['latitude'],
#     c=residual_df['residual'],
#     cmap='coolwarm',
#     alpha=0.5,
#     s=10
# )

# plt.colorbar(scatter, label='Residuals (PKR)')

# plt.xlabel('Longitude')
# plt.ylabel('Latitude')
# plt.title('Spatial Distribution of Model Residuals')

# plt.show()

# print("Positive residuals:",
#       (residual_df['residual'] > 0).sum())

# print("Negative residuals:",
#       (residual_df['residual'] < 0).sum())

# print("Minimum residual:",
#       residual_df['residual'].min())

# print("Maximum residual:",
#       residual_df['residual'].max())

# limit = max(
#     abs(residual_df['residual'].min()),
#     abs(residual_df['residual'].max())
# )

# plt.figure(figsize=(10, 7))

# scatter = plt.scatter(
#     residual_df['longitude'],
#     residual_df['latitude'],
#     c=residual_df['residual'],
#     cmap='coolwarm',
#     vmin=-limit,
#     vmax=limit,
#     alpha=0.6,
#     s=10
# )

# plt.colorbar(scatter, label='Residuals (PKR)')

# plt.xlabel('Longitude')
# plt.ylabel('Latitude')
# plt.title('Spatial Distribution of Model Residuals')

# plt.show()

# Prepare geographical coordinates
coordinates = residual_df[
    ['longitude', 'latitude']
].to_numpy()

# Create spatial weights using 5 nearest neighbors
weights = KNN.from_array(
    coordinates,
    k=5
)

# Row-standardize spatial weights
weights.transform = 'R'

# Calculate Moran's I
moran = Moran(
    residual_df['residual'].to_numpy(),
    weights,
    permutations=999
)

print("\nMoran's I Results:")
print("Moran's I:", moran.I)
print("Expected I:", moran.EI)
print("P-value:", moran.p_sim)

print("\nSpatial weights created successfully!")
print("Number of properties:", weights.n)
print("Neighbors for first property:", weights.neighbors[0])