
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.preprocessing import FunctionTransformer
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# print("Project root directory:", PROJECT_ROOT )

# Load cleaned dataset
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Shape:", df.shape)

# Features to investigate
features = [
    'price',
    'area_in_marla',
    'bedrooms',
    'baths'
]

# Calculate skewness
print("\nSkewness of numerical features:")

skewness = df[features].skew()

print(skewness)

# Interpret skewness
print("\nSkewness interpretation:")

for feature, value in skewness.items():

    if value > 0:
        print(f"{feature}: Positively skewed (Right skewed)")

    elif value < 0:
        print(f"{feature}: Negatively skewed (Left skewed)")

    else:
        print(f"{feature}: Symmetric")

# for feature in features:

#     plt.figure(figsize=(8, 4))

#     plt.hist(df[feature].dropna(), bins=50)

#     plt.title(f"Distribution of {feature}")
#     plt.xlabel(feature)
#     plt.ylabel("Frequency")

#     plt.tight_layout()
#     plt.show()


# print("\nSkewness before and after log transformation:")

# for feature in ['price', 'area_in_marla']:

#     original_skew = df[feature].skew()

#     log_skew = np.log1p(df[feature]).skew()

#     print(f"\n{feature}")
#     print("Original skewness:", original_skew)
#     print("Log skewness:", log_skew)

# log_transformer = FunctionTransformer(
#     np.log1p
# )

# area_transformed = log_transformer.transform(
#     df[['area_in_marla']]
# )

# print("Original shape:", df[['area_in_marla']].shape)
# print("Transformed shape:", area_transformed.shape)

# print("\nFirst 5 original values:")
# print(df['area_in_marla'].head())

# print("\nFirst 5 transformed values:")
# print(area_transformed[:5])





# area_pipeline = Pipeline([
#     ('log_transform', FunctionTransformer(np.log1p))
# ])

# area_pipeline.fit(df[['area_in_marla']])

# area_pipeline_result = area_pipeline.transform(
#     df[['area_in_marla']]
# )

# print("\nArea pipeline results:")
# print(area_pipeline_result[:5])

# Create Yeo-Johnson transformer
power_transformer = PowerTransformer(
    method='yeo-johnson',
    standardize=False
)

# Transform area
area_power_transformed = power_transformer.fit_transform(
    df[['area_in_marla']]
)

# Calculate skewness after transformation
area_power_skew = pd.Series(
    area_power_transformed.ravel()
).skew()

print("\nYeo-Johnson Transformation:")
print("Original skewness:", df['area_in_marla'].skew())
print("Transformed skewness:", area_power_skew)


price_power_transformed = power_transformer.fit_transform(
    df[['price']]
)

price_power_skew = pd.Series(
    price_power_transformed.ravel()
).skew()

# print("\nYeo-Johnson Transformation - Price:")
# print("Original skewness:", df['price'].skew())
# print("Transformed skewness:", price_power_skew)


from sklearn.preprocessing import PowerTransformer
import numpy as np

# Example data containing positive values
positive_data = np.array([[5], [10], [15], [20], [30]])

# Example data containing zero and negative values
mixed_data = np.array([[-5], [0], [5], [10], [20]])

# Box-Cox experiment
box_cox = PowerTransformer(method='box-cox')

box_cox_result = box_cox.fit_transform(positive_data)

print("Box-Cox transformation:")
print(box_cox_result)

# Yeo-Johnson experiment
yeo_johnson = PowerTransformer(method='yeo-johnson')

yeo_result = yeo_johnson.fit_transform(mixed_data)

print("\nYeo-Johnson transformation:")
print(yeo_result)
