
from pathlib import Path
import pandas as pd

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load cleaned dataset
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
df = pd.read_csv(DATA_PATH)

# Equal-frequency binning
df['area_group'] = pd.qcut(
    df['area_in_marla'],
    q=4,
    labels=['Small', 'Medium', 'Large', 'Very Large']
)

# Display number of properties in each group
print("Properties in each area group:")
print(df['area_group'].value_counts().sort_index())

# Average house price in each group
print("\nAverage house price by area group:")
print(df.groupby('area_group', observed=True)['price'].mean())
print("\nMedian house price by area group:")

print(
    df.groupby('area_group', observed=True)['price'].median()
)
print("\nDataset data types:")
print(df.dtypes)

print("\nSample values from object columns:")

for col in df.select_dtypes(include='object').columns:
    print(f"\n{col}:")
    print(df[col].dropna().sample(5, random_state=42).tolist())