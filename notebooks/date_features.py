from pathlib import Path
import pandas as pd

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load cleaned data
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
df = pd.read_csv(DATA_PATH)

# Convert date column to datetime
df['date_added'] = pd.to_datetime(df['date_added'])

# Extract day name
df['day_name'] = df['date_added'].dt.day_name()

# Count listings for each day
print("Property listings by day of the week:")
print(
    df['day_name']
    .value_counts()
    .reindex([
        'Monday', 'Tuesday', 'Wednesday',
        'Thursday', 'Friday', 'Saturday', 'Sunday'
    ])
)

print("\nAverage price by listing day:")
print(
    df.groupby('day_name')['price']
    .mean()
    .sort_values(ascending=False)
)

print("\nMedian price by listing day:")
print(
    df.groupby('day_name')['price']
    .median()
    .sort_values(ascending=False)
)

df['day_of_month'] = df['date_added'].dt.day

print("Average price by day of month:")
print(df.groupby('day_of_month')['price'].mean())

print("\nMedian price by day of month:")
print(df.groupby('day_of_month')['price'].median())

print("\nNumber of listings by day of month:")
print(
    df['day_of_month']
    .value_counts()
    .sort_index()
)

# Extract quarter from date_added
df['quarter'] = df['date_added'].dt.quarter

# Number of listings in each quarter
print("Listings by quarter:")
print(df['quarter'].value_counts().sort_index())

# Mean price by quarter
print("\nAverage price by quarter:")
print(df.groupby('quarter')['price'].mean().sort_index())

# Median price by quarter
print("\nMedian price by quarter:")
print(df.groupby('quarter')['price'].median().sort_index())

df['year'] = df['date_added'].dt.year

# Average price by year and quarter
print("Average price by year and quarter:")
print(
    df.groupby(['year', 'quarter'])['price']
    .mean()
    .unstack()
)

# Median price by year and quarter
print("\nMedian price by year and quarter:")
print(
    df.groupby(['year', 'quarter'])['price']
    .median()
    .unstack()
)

# Number of listings by year and quarter
print("\nNumber of listings by year and quarter:")
print(
    df.groupby(['year', 'quarter'])['price']
    .count()
    .unstack()
)


df['month'] = df['date_added'].dt.month
print("Median price by year and month:")

print(
    df.groupby(['year', 'month'])['price']
    .median()
    .unstack()
)

print("Number of listings by year and month:")

print(
    df.groupby(['year', 'month'])['price']
    .count()
    .unstack()
)