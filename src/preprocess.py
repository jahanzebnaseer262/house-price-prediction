
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "zameen-updated.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed"


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

def load_data():

    df = pd.read_csv(RAW_DATA_PATH)

    print("Dataset loaded successfully!")
    print("Shape:", df.shape)

    return df


# --------------------------------------------------
# 2. CLEAN DATA
# --------------------------------------------------

def clean_data(df):

    # ----------------------------------------------
    # A. Remove previously confirmed duplicates
    # ----------------------------------------------

    df = df.drop(
        index=[138417, 125681],
        errors="ignore"
    )

    # ----------------------------------------------
    # B. Apply verified price corrections
    # ----------------------------------------------

    df.loc[379, "price"] = 1_500_000_000
    df.loc[138415, "price"] = 950_000_000

    # ----------------------------------------------
    # C. Select properties for sale
    # ----------------------------------------------

    sale_df = df[
        df["purpose"] == "For Sale"
    ].copy()

    # ----------------------------------------------
    # D. Convert area into Marla
    # ----------------------------------------------

    sale_df["area_in_marla"] = sale_df["Area Size"]

    sale_df.loc[
        sale_df["Area Type"] == "Kanal",
        "area_in_marla"
    ] *= 20

    # ----------------------------------------------
    # E. Extract date features
    # ----------------------------------------------

    sale_df["date_added"] = pd.to_datetime(
        sale_df["date_added"],
        errors="coerce"
    )

    sale_df["listing_year"] = sale_df["date_added"].dt.year
    sale_df["listing_month"] = sale_df["date_added"].dt.month

    # ----------------------------------------------
    # F. Group rare locations
    # ----------------------------------------------

    location_counts = sale_df["location"].value_counts()

    rare_locations = location_counts[
        location_counts < 10
    ].index

    sale_df["location_grouped"] = sale_df["location"].where(
        ~sale_df["location"].isin(rare_locations),
        "Other"
    )

    # ----------------------------------------------
    # G. Identify invalid coordinates
    # ----------------------------------------------

    invalid_mask = (
        (sale_df["latitude"] < 23) |
        (sale_df["latitude"] > 38) |
        (sale_df["longitude"] < 60) |
        (sale_df["longitude"] > 78)
    )

    sale_df.loc[
        invalid_mask,
        ["latitude", "longitude"]
    ] = np.nan

    clean_df = sale_df.copy()

    # ----------------------------------------------
    # H. Correct invalid bathroom value
    # ----------------------------------------------

    clean_df.loc[
        clean_df["baths"] == 403,
        "baths"
    ] = np.nan

    # ----------------------------------------------
    # I. Replace zero area with missing values
    # ----------------------------------------------

    clean_df.loc[
        clean_df["area_in_marla"] == 0,
        "area_in_marla"
    ] = np.nan

    # ----------------------------------------------
    # J. Replace zero bedrooms and bathrooms
    # ----------------------------------------------

    clean_df["bedrooms"] = clean_df["bedrooms"].replace(
        0, np.nan
    )

    clean_df["baths"] = clean_df["baths"].replace(
        0, np.nan
    )

    print("\nZero value verification:")

    print(
        "Zero bedrooms remaining:",
        (clean_df["bedrooms"] == 0).sum()
    )

    print(
        "Zero bathrooms remaining:",
        (clean_df["baths"] == 0).sum()
    )

    # ----------------------------------------------
    # K. Apply area corrections
    # ----------------------------------------------

    area_corrections = {

        149501: 10.2,
        142777: 1300,
        138050: 4.2,
        53281: 4.1,
        130181: 3,
        137111: 1.1,
        123329: 0.8,
        168290: 12,

        68989: 2.2,
        168201: 25,
        151624: 2.2,
        161243: 30,

        35397: 40,
        162517: 19,
        134818: 10,
        101127: 160,

        164745: 25,
        168251: 23,
        43834: 10,
        104580: 10,
        106373: 10,
        123245: 10,
        130148: 10,
        77003: 10,

        105035: 25,
        85499: 385,

        157681: 20
    }

    for idx, area in area_corrections.items():

        if idx in clean_df.index:

            clean_df.loc[
                idx,
                "area_in_marla"
            ] = area

        else:

            print(
                f"Warning: Area correction index {idx} not found!"
            )

    # ----------------------------------------------
    # L. Apply price corrections
    # ----------------------------------------------

    price_corrections = {

        138050: 4_750_000,
        165482: 30_000_000,
        43174: 69_000_000,
        35397: 145_000_000,

        51612: 800_000_000,
        45918: 37_500_000,
        2850: 520_000_000,
        28094: 28_500_000
    }

    for idx, price in price_corrections.items():

        if idx in clean_df.index:

            clean_df.loc[
                idx,
                "price"
            ] = price

        else:

            print(
                f"Warning: Price correction index {idx} not found!"
            )

    # ----------------------------------------------
    # M. Correct bedrooms and bathrooms
    # ----------------------------------------------

    property_corrections = {

        35397: {
            "bedrooms": 6,
            "baths": 7
        }
    }

    for idx, corrections in property_corrections.items():

        if idx in clean_df.index:

            for column, value in corrections.items():

                clean_df.loc[
                    idx,
                    column
                ] = value

        else:

            print(
                f"Warning: Property correction index {idx} not found!"
            )

    # ----------------------------------------------
    # N. Remove unreliable records and duplicates
    # ----------------------------------------------

    rows_to_drop = [
        121262,
        92290,
        88874,
        125027
    ]

    existing_indices = [
        idx for idx in rows_to_drop
        if idx in clean_df.index
    ]

    clean_df = clean_df.drop(
        index=rows_to_drop,
        errors="ignore"
    )

    print(
        "\nUnreliable and duplicate records removed:",
        len(existing_indices)
    )

    print("Removed indices:", existing_indices)

    # ----------------------------------------------
    # O. Remove potential rental listings
    # ----------------------------------------------

    # These URL patterns identified the 65 candidates.
    # This is a URL-based heuristic, not manual verification.

    rental_pattern = (
        r"for[_-]rent(?=[_-]|$)|"
        r"available[_-]for[_-]rent(?=[_-]|$)|"
        r"available[_-]on[_-]rent(?=[_-]|$)|"
        r"available[_-]to[_-]rent(?=[_-]|$)"
    )

    rental_mask = clean_df["page_url"].fillna("").str.lower().str.contains(
        rental_pattern,
        regex=True,
        na=False
    )

    rental_records = clean_df.loc[
        rental_mask
    ].copy()

    print("\nPotential rental records identified:")
    print("Records:", len(rental_records))

    # Save removed records for future review or recovery.
    PROCESSED_DATA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    rental_output_path = (
        PROCESSED_DATA_PATH / "removed_rental_candidates.csv"
    )

    rental_records.to_csv(
        rental_output_path,
        index=True
    )

    print(
        "Rental candidates saved at:",
        rental_output_path
    )

    clean_df = clean_df.loc[
        ~rental_mask
    ].copy()

    print(
        "Potential rental records removed:",
        len(rental_records)
    )

    # ----------------------------------------------
    # P. Remove invalid target prices
    # ----------------------------------------------

    invalid_price_count = (
        clean_df["price"] <= 0
    ).sum()

    clean_df = clean_df[
        clean_df["price"] > 0
    ].copy()

    print(
        f"Invalid price records removed: {invalid_price_count}"
    )

    # ----------------------------------------------
    # Q. Verify previous corrections
    # ----------------------------------------------

    check_indices = [

        142777,
        68989,
        168201,
        151624,
        161243,
        43174,
        35397,
        162517,
        134818,
        101127,
        102431,
        164745,
        168251,
        43834,
        104580,
        106373,
        123245,
        130148,
        77003,
        105035,
        85499
    ]

    print("\nPreviously corrected records:")

    available_indices = [
        idx for idx in check_indices
        if idx in clean_df.index
    ]

    if available_indices:

        print(
            clean_df.loc[
                available_indices,
                [
                    "price",
                    "area_in_marla",
                    "bedrooms",
                    "baths"
                ]
            ].to_string()
        )

    # ----------------------------------------------
    # R. Verify latest Top 20 corrections
    # ----------------------------------------------

    latest_indices = [
        157681,
        51612,
        45918,
        2850,
        28094
    ]

    print("\nLatest Top 20 error corrections verification:")

    available_latest_indices = [
        idx for idx in latest_indices
        if idx in clean_df.index
    ]

    if available_latest_indices:

        print(
            clean_df.loc[
                available_latest_indices,
                [
                    "city",
                    "location",
                    "property_type",
                    "price",
                    "area_in_marla",
                    "bedrooms",
                    "baths"
                ]
            ].to_string()
        )

    # ----------------------------------------------
    # S. Verify previous farmhouse corrections
    # ----------------------------------------------

    print("\nPrevious farmhouse corrections verification:")

    for idx in [92290, 88874, 101127, 102431]:

        if idx in clean_df.index:

            print(
                f"Index {idx}:",
                clean_df.loc[
                    idx,
                    [
                        "price",
                        "area_in_marla",
                        "property_type"
                    ]
                ].to_dict()
            )

        else:

            print(
                f"Index {idx}: Removed or not present"
            )

    # ----------------------------------------------
    # T. Verify duplicate removal
    # ----------------------------------------------

    print("\nDuplicate verification:")

    for idx in [76598, 125027]:

        if idx in clean_df.index:

            print(f"Index {idx}: Retained")

        else:

            print(f"Index {idx}: Removed or not present")

    # ----------------------------------------------
    # U. Verify final cleaning
    # ----------------------------------------------

    print("\nData cleaning completed!")

    print("Original shape:", df.shape)
    print("Sale dataset shape:", sale_df.shape)
    print("Cleaned dataset shape:", clean_df.shape)

    print("\nPrice validation:")

    print(
        "Minimum price:",
        clean_df["price"].min()
    )

    print(
        "Invalid prices remaining:",
        (clean_df["price"] <= 0).sum()
    )

    return clean_df


# --------------------------------------------------
# 3. SAVE CLEANED DATA
# --------------------------------------------------

def save_data(df):

    PROCESSED_DATA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DATA_PATH / "cleaned_data.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nCleaned dataset saved successfully!")
    print("Saved at:", output_path)


# --------------------------------------------------
# 4. PREPARE FEATURES AND TARGET
# --------------------------------------------------

def prepare_features_target(df):

    features = [

        "property_type",
        "city",
        "location_grouped",
        "latitude",
        "longitude",
        "bedrooms",
        "baths",
        "area_in_marla"
    ]

    X = df[features]
    y = df["price"]

    print("\nFeatures and target prepared successfully!")

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y


# --------------------------------------------------
# 5. SPLIT DATA
# --------------------------------------------------

def split_data(X, y, df):

    price_categories = pd.qcut(
        y,
        q=5
    )

    combined_strata = (
        df["city"].astype(str) +
        "_" +
        price_categories.astype(str)
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=combined_strata
    )

    print("\nTrain-test split completed!")

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train shape:", y_train.shape)
    print("y_test shape:", y_test.shape)

    return X_train, X_test, y_train, y_test


# --------------------------------------------------
# 6. IDENTIFY FEATURE TYPES
# --------------------------------------------------

def get_feature_types():

    numerical_features = [
        "latitude",
        "longitude",
        "bedrooms",
        "baths",
        "area_in_marla"
    ]

    categorical_features = [
        "property_type",
        "city",
        "location_grouped"
    ]

    return numerical_features, categorical_features


# --------------------------------------------------
# 7. NUMERICAL PIPELINE
# --------------------------------------------------

def create_numerical_pipeline():

    numerical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            MinMaxScaler()
        )

    ])

    return numerical_pipeline


# --------------------------------------------------
# 8. CATEGORICAL PIPELINE
# --------------------------------------------------

def create_categorical_pipeline():

    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )
        )

    ])

    return categorical_pipeline


# --------------------------------------------------
# 9. CREATE PREPROCESSOR
# --------------------------------------------------

def create_preprocessor(
    numerical_features,
    categorical_features
):

    numerical_pipeline = create_numerical_pipeline()

    categorical_pipeline = create_categorical_pipeline()

    preprocessor = ColumnTransformer([

        (
            "num",
            numerical_pipeline,
            numerical_features
        ),

        (
            "cat",
            categorical_pipeline,
            categorical_features
        )

    ])

    return preprocessor


# --------------------------------------------------
# 10. TRANSFORM DATA
# --------------------------------------------------

def transform_data(preprocessor, X_train, X_test):

    X_train_prepared = preprocessor.fit_transform(
        X_train
    )

    X_test_prepared = preprocessor.transform(
        X_test
    )

    print("\nPreprocessing completed!")

    print(
        "X_train_prepared shape:",
        X_train_prepared.shape
    )

    print(
        "X_test_prepared shape:",
        X_test_prepared.shape
    )

    return X_train_prepared, X_test_prepared


# --------------------------------------------------
# 11. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    df = load_data()

    clean_df = clean_data(df)

    save_data(clean_df)

    X, y = prepare_features_target(clean_df)

    print("\nMissing values:")

    missing_values = clean_df.isnull().sum()

    print(
        missing_values[
            missing_values > 0
        ]
    )

    X_train, X_test, y_train, y_test = split_data(
        X,
        y,
        clean_df
    )

    numerical_features, categorical_features = get_feature_types()

    numerical_pipeline = create_numerical_pipeline()

    categorical_pipeline = create_categorical_pipeline()

    print(
        "\nNumerical and categorical pipelines created successfully!"
    )

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features
    )

    print("\nColumnTransformer created successfully!")

    X_train_prepared, X_test_prepared = transform_data(
        preprocessor,
        X_train,
        X_test
    )

    print(
        "\nTraining:",
        np.isnan(X_train_prepared.data).sum()
    )

    print(
        "Testing:",
        np.isnan(X_test_prepared.data).sum()
    )

    feature_names = preprocessor.get_feature_names_out()

    print(
        "\nTotal transformed features:",
        len(feature_names)
    )

    print("\nFirst 15 feature names:")
    print(feature_names[:15])
