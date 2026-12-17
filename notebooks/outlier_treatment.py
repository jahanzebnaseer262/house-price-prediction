
import sys
import numpy as np
import pandas as pd

from pathlib import Path

# --------------------------------------------------
# 1. Import project preprocessing functions
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import load_data, clean_data


# --------------------------------------------------
# 2. Load and clean data
# --------------------------------------------------

print("\nLoading corrected dataset...")
print("=" * 65)

df = load_data()
clean_df = clean_data(df)

print("Dataset loaded successfully!")
print("Dataset shape:", clean_df.shape)


# --------------------------------------------------
# 3. Define IQR analysis function
# --------------------------------------------------

def analyze_outliers(data, group_column):

    results = []

    for group_name, group in data.groupby(group_column):

        prices = group["price"].dropna()

        q1 = prices.quantile(0.25)
        q3 = prices.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        potential_outliers = prices[
            (prices < lower_bound) |
            (prices > upper_bound)
        ]

        results.append({

            group_column: group_name,

            "Total Properties": len(prices),

            "Minimum Price": prices.min(),

            "Q1": q1,

            "Median Price": prices.median(),

            "Q3": q3,

            "Maximum Price": prices.max(),

            "IQR": iqr,

            "Lower Bound": lower_bound,

            "Upper Bound": upper_bound,

            "Potential Outliers": len(potential_outliers),

            "Outlier Percentage": (
                len(potential_outliers) / len(prices)
            ) * 100

        })

    return pd.DataFrame(results)


# --------------------------------------------------
# 4. Analyze prices by property type
# --------------------------------------------------

print("\nOUTLIER ANALYSIS BY PROPERTY TYPE")
print("=" * 100)

property_type_results = analyze_outliers(
    clean_df,
    "property_type"
)

property_type_results = property_type_results.sort_values(
    "Outlier Percentage",
    ascending=False
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print(
    property_type_results.to_string(
        index=False,
        formatters={
            "Minimum Price": "{:,.0f}".format,
            "Q1": "{:,.0f}".format,
            "Median Price": "{:,.0f}".format,
            "Q3": "{:,.0f}".format,
            "Maximum Price": "{:,.0f}".format,
            "IQR": "{:,.0f}".format,
            "Lower Bound": "{:,.0f}".format,
            "Upper Bound": "{:,.0f}".format,
            "Outlier Percentage": "{:.2f}%".format
        }
    )
)


# --------------------------------------------------
# 5. Analyze prices by property type and city
# --------------------------------------------------

print("\nOUTLIER ANALYSIS BY PROPERTY TYPE AND CITY")
print("=" * 100)

city_type_results = []

for (property_type, city), group in clean_df.groupby(
    ["property_type", "city"]
):

    prices = group["price"].dropna()

    q1 = prices.quantile(0.25)
    q3 = prices.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = prices[
        (prices < lower_bound) |
        (prices > upper_bound)
    ]

    city_type_results.append({

        "Property Type": property_type,

        "City": city,

        "Total Properties": len(prices),

        "Median Price": prices.median(),

        "Upper Bound": upper_bound,

        "Maximum Price": prices.max(),

        "Potential Outliers": len(outliers),

        "Outlier Percentage": (
            len(outliers) / len(prices)
        ) * 100

    })


city_type_results = pd.DataFrame(city_type_results)

city_type_results = city_type_results.sort_values(
    "Outlier Percentage",
    ascending=False
)

print(
    city_type_results.to_string(
        index=False,
        formatters={
            "Median Price": "{:,.0f}".format,
            "Upper Bound": "{:,.0f}".format,
            "Maximum Price": "{:,.0f}".format,
            "Outlier Percentage": "{:.2f}%".format
        }
    )
)


# --------------------------------------------------
# 6. Investigate suspiciously low prices
# --------------------------------------------------

print("\nSUSPICIOUSLY LOW PROPERTY PRICES")
print("=" * 100)

low_price_properties = clean_df[
    clean_df["price"] < 100_000
].copy()

columns_to_display = [
    "city",
    "location",
    "property_type",
    "price",
    "area_in_marla",
    "bedrooms",
    "baths"
]

print("Properties below PKR 100,000:")
print("Total:", len(low_price_properties))

print(
    low_price_properties[columns_to_display]
    .sort_values("price")
    .to_string()
)


# --------------------------------------------------
# 7. Save analysis results
# --------------------------------------------------

output_dir = PROJECT_ROOT / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

property_type_results.to_csv(
    output_dir / "outliers_by_property_type.csv",
    index=False
)

city_type_results.to_csv(
    output_dir / "outliers_by_property_type_and_city.csv",
    index=False
)

low_price_properties.to_csv(
    output_dir / "suspiciously_low_prices.csv",
    index=True
)

print("\nAnalysis files saved successfully!")

print(
    output_dir / "outliers_by_property_type.csv"
)

print(
    output_dir / "outliers_by_property_type_and_city.csv"
)

print(
    output_dir / "suspiciously_low_prices.csv"
)

print("\nOutlier analysis completed!")
