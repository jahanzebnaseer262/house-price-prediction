
import sys
import pandas as pd
from pathlib import Path

# ==================================================
# 1. PROJECT PATHS AND IMPORTS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_PATH))

from preprocess import load_data, clean_data


# ==================================================
# 2. LOAD AND CLEAN DATASET
# ==================================================

print("=" * 60)
print("LOADING AND CLEANING DATASET")
print("=" * 60)

df = load_data()

print("Original dataset shape:", df.shape)

clean_df = clean_data(df)

print("Cleaned dataset shape:", clean_df.shape)


# ==================================================
# 3. PREPARE URL TEXT
# ==================================================

url_text = (
    clean_df["page_url"]
    .fillna("")
    .str.lower()
)


# ==================================================
# 4. IDENTIFY POTENTIAL ACTUAL RENTAL LISTINGS
# ==================================================

# Match actual "for rent" phrases.
# Do not match "for rental income" or "for rental investor".

actual_rental_pattern = (
    r"for[_-]rent(?=[_-]|$)|"
    r"available[_-]for[_-]rent(?=[_-]|$)|"
    r"available[_-]on[_-]rent(?=[_-]|$)|"
    r"available[_-]to[_-]rent(?=[_-]|$)"
)

actual_rental_mask = url_text.str.contains(
    actual_rental_pattern,
    regex=True,
    na=False
)

actual_rentals = clean_df.loc[
    actual_rental_mask
].copy()


# ==================================================
# 5. IDENTIFY OTHER LISTINGS MENTIONING RENT
# ==================================================

rent_mention_mask = url_text.str.contains(
    "rent",
    regex=False,
    na=False
)

rental_income_mask = (
    rent_mention_mask & ~actual_rental_mask
)

rental_income_candidates = clean_df.loc[
    rental_income_mask
].copy()


# ==================================================
# 6. DISPLAY CLASSIFICATION SUMMARY
# ==================================================

print("\n" + "=" * 60)
print("RENTAL CLASSIFICATION RESULTS")
print("=" * 60)

total_records = len(clean_df)
actual_rental_count = len(actual_rentals)
rental_income_count = len(rental_income_candidates)

print(f"Total cleaned records: {total_records:,}")

print(
    f"Potential actual rental listings: "
    f"{actual_rental_count:,}"
)

print(
    f"Other listings mentioning rent: "
    f"{rental_income_count:,}"
)

if total_records > 0:
    print(
        f"Potential rental percentage: "
        f"{actual_rental_count / total_records * 100:.2f}%"
    )


# ==================================================
# 7. SAVE CLASSIFICATION RESULTS
# ==================================================

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

actual_rental_path = (
    OUTPUT_DIR / "potential_actual_rentals.csv"
)

rental_income_path = (
    OUTPUT_DIR / "rental_income_candidates.csv"
)

actual_rentals.to_csv(
    actual_rental_path,
    index=True
)

rental_income_candidates.to_csv(
    rental_income_path,
    index=True
)

print("\nFiles saved successfully:")
print(actual_rental_path)
print(rental_income_path)


# ==================================================
# 8. DISPLAY FIRST 20 ACTUAL RENTAL CANDIDATES
# ==================================================

columns_to_display = [
    "property_type",
    "price",
    "location",
    "city",
    "area_in_marla",
    "page_url"
]

print("\n" + "=" * 60)
print("FIRST 20 POTENTIAL ACTUAL RENTAL LISTINGS")
print("=" * 60)

if not actual_rentals.empty:
    print(
        actual_rentals[columns_to_display]
        .head(20)
        .to_string()
    )
else:
    print("No potential rental listings found.")


# ==================================================
# 9. DISPLAY FIRST 20 OTHER RENT MENTIONS
# ==================================================

print("\n" + "=" * 60)
print("FIRST 20 OTHER LISTINGS MENTIONING RENT")
print("=" * 60)

if not rental_income_candidates.empty:
    print(
        rental_income_candidates[columns_to_display]
        .head(20)
        .to_string()
    )
else:
    print("No additional rental mentions found.")


# ==================================================
# 10. PRICE DISTRIBUTION OF POTENTIAL RENTALS
# ==================================================

print("\n" + "=" * 60)
print("POTENTIAL RENTAL PRICE DISTRIBUTION")
print("=" * 60)

if not actual_rentals.empty:

    print("\nPrice statistics:")

    print(
        actual_rentals["price"]
        .describe()
        .apply(lambda x: f"{x:,.2f}")
    )

    print("\nPotential rentals by price range:")

    price_ranges = [
        (0, 100_000),
        (100_000, 500_000),
        (500_000, 1_000_000),
        (1_000_000, 5_000_000),
        (5_000_000, float("inf"))
    ]

    for lower, upper in price_ranges:

        count = actual_rentals[
            (actual_rentals["price"] >= lower) &
            (actual_rentals["price"] < upper)
        ].shape[0]

        if upper == float("inf"):
            range_label = f"PKR {lower:,.0f} and above"
        else:
            range_label = (
                f"PKR {lower:,.0f} to {upper:,.0f}"
            )

        print(f"{range_label}: {count:,} records")

else:
    print("No potential rental records to analyze.")


# ==================================================
# 11. PRICE DISTRIBUTION BY PROPERTY TYPE
# ==================================================

print("\n" + "=" * 60)
print("POTENTIAL RENTALS BY PROPERTY TYPE")
print("=" * 60)

if not actual_rentals.empty:

    property_summary = (
        actual_rentals
        .groupby("property_type")["price"]
        .agg(
            count="count",
            minimum="min",
            median="median",
            maximum="max"
        )
        .sort_values("count", ascending=False)
    )

    print(property_summary.to_string())

    price_summary_path = (
        OUTPUT_DIR / "potential_rental_price_summary.csv"
    )

    property_summary.to_csv(price_summary_path)

    print("\nPrice summary saved:")
    print(price_summary_path)

else:
    print("No records available.")


# ==================================================
# 12. COMPLETION
# ==================================================

print("\n" + "=" * 60)
print("CLASSIFICATION AND ANALYSIS COMPLETED!")
print("=" * 60)

print("Original cleaned dataset was not modified.")
print("No records were deleted.")
