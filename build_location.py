"""Read-only: list city/location pairs and coordinates from cleaned_data.csv.

Run from the project root:  python build_locations.py
Writes one new file: locations_full.csv
"""
import pandas as pd

KEYS = ["city", "location_grouped"]
df = pd.read_csv("data/processed/cleaned_data.csv",
                 usecols=KEYS + ["latitude", "longitude"]).dropna()

groups = df.groupby(KEYS)
table = groups[["latitude", "longitude"]].median()
table["rows"] = groups.size()
# Spread of the middle 90% of listings, in degrees (0.01 is about 1 km)
for col, name in [("latitude", "lat_spread"), ("longitude", "lon_spread")]:
    table[name] = groups[col].quantile(0.95) - groups[col].quantile(0.05)

table.round(6).reset_index().to_csv("locations_full.csv", index=False)
print(f"{len(df):,} listings -> {len(table)} city/location pairs")
print(table.groupby(level="city").size().to_string())