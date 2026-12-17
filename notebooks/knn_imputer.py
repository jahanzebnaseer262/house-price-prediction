
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer, KNNImputer

# Small demonstration dataset
data = pd.DataFrame({
    'bedrooms': [2, 3, 3, 4, 5],
    'area': [5, 8, 10, 12, 15],
    'baths': [1, 2, np.nan, 3, 4]
})

print("Original data:")
print(data)

# Simple Imputer
simple_imputer = SimpleImputer(strategy='median')

simple_result = pd.DataFrame(
    simple_imputer.fit_transform(data),
    columns=data.columns
)

print("\nSimple Imputer result:")
print(simple_result)

# KNN Imputer
knn_imputer = KNNImputer(n_neighbors=2)

knn_result = pd.DataFrame(
    knn_imputer.fit_transform(data),
    columns=data.columns
)

print("\nKNN Imputer result:")
print(knn_result)
# Change the missing value in a copy
data_test = data.copy()

data_test.loc[2, 'baths'] = np.nan

# Use different numbers of neighbors
for k in [1, 2, 3, 4]:
    imputer = KNNImputer(n_neighbors=k)

    result = imputer.fit_transform(data_test)

    print(f"K = {k}: {result[2, 2]}")