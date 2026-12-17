
import numpy as np
import pandas as pd

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer

data = pd.DataFrame({
    'bedrooms': [2, 3, 3, 4, 5],
    'area': [5, 8, 10, 12, 15],
    'baths': [1, 2, np.nan, 3, 4]
})

print("Original data:")
print(data)

# Create IterativeImputer
imputer = IterativeImputer(
    max_iter=10,
    random_state=42
)

# Fit and transform
result = imputer.fit_transform(data)

result_df = pd.DataFrame(
    result,
    columns=data.columns
)

print("\nIterative Imputer result:")
print(result_df)
