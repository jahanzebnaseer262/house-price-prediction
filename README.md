# Pakistan House Price Prediction

An end-to-end Machine Learning application that predicts residential property prices in Pakistan using historical property listing data from 2018 and 2019. The project combines data analysis, data cleaning, feature engineering, machine learning, a FastAPI backend, and a Flutter Android application.

The objective is to make property price estimation more accessible by allowing users to enter property details in a mobile application and receive an estimated price in Pakistani Rupees (PKR).

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Data Source and Dataset](#data-source-and-dataset)
3. [Project Objectives](#project-objectives)
4. [Project Architecture](#project-architecture)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Data Cleaning and Preprocessing](#data-cleaning-and-preprocessing)
7. [Feature Engineering and Selection](#feature-engineering-and-selection)
8. [Machine Learning Experiments](#machine-learning-experiments)
9. [Final Model](#final-model)
10. [Model Evaluation](#model-evaluation)
11. [Backend Development with FastAPI](#backend-development-with-fastapi)
12. [Flutter Android Application](#flutter-android-application)
13. [Project Structure](#project-structure)
14. [Installation and Setup](#installation-and-setup)
15. [Running the Application](#running-the-application)
16. [Limitations](#limitations)
17. [Future Improvements](#future-improvements)

---

## Project Overview

Real estate prices vary considerably depending on location, property type, covered area, number of bedrooms, bathrooms, and other characteristics.

Estimating a property's market value manually can be difficult, particularly when comparing properties across different cities and locations.

This project explores how Machine Learning can help estimate property prices using historical real estate listing information.

The project was developed in several stages:

- Collecting and inspecting historical property data.
- Performing exploratory data analysis (EDA).
- Cleaning inaccurate, duplicate, incomplete, and suspicious records.
- Engineering useful features.
- Experimenting with different regression algorithms.
- Selecting and evaluating a final Extra Trees Regressor.
- Developing a REST API using FastAPI.
- Building a Flutter Android application.
- Connecting the Flutter application to the trained model through the API.

The final application allows users to provide property information and receive an estimated property price.

## Data Source and Dataset

### Source

The dataset is based on property listings published on **[Zameen.com](https://www.zameen.com/)**, a Pakistani real estate platform.

The project uses historical listing data from:

- **2018**
- **2019**

These records represent historical property listings rather than a live connection to Zameen.com.

### Dataset Files

The project contains the following dataset files:

| File | Description |
|---|---|
| `zameen-property-data.csv` | Original property dataset |
| `zameen-updated.csv` | Dataset used in the preprocessing workflow |

### Dataset Characteristics

The original dataset contained approximately 168,446 records, including properties listed for sale and rent.

The dataset included information such as:

- Property type
- City
- Location
- Latitude and longitude
- Number of bedrooms
- Number of bathrooms
- Property area
- Property price
- Listing purpose
- Listing date
- Agency and agent information

The project focuses on properties listed **For Sale** because the prediction target is the sale price.

### Important Dataset Consideration

The model is trained on historical data from 2018 and 2019. Real estate prices can change substantially over time because of inflation, economic conditions, development, demand, and changes in the property market.

Therefore, predictions should be interpreted as estimates based on historical patterns learned from the dataset, not guaranteed present-day market valuations.

---

## Project Objectives

The main objectives of this project are:

1. Understand the characteristics and distribution of Pakistan's historical property listing data.
2. Identify and handle missing, incorrect, duplicate, and suspicious records.
3. Investigate the relationship between property features and prices.
4. Compare different Machine Learning regression algorithms.
5. Develop a model that can estimate property prices from relevant property characteristics.
6. Deploy the trained model through a REST API.
7. Integrate the API with a Flutter Android application.

---

## Project Architecture

The application follows a simple client-server architecture.

```text
                 USER
                   |
                   v
        FLUTTER ANDROID APPLICATION
                   |
                   | Property Details
                   v
              FASTAPI BACKEND
                   |
                   v
          REQUEST VALIDATION
                   |
                   v
       TRAINED ML PIPELINE (.joblib)
                   |
                   v
          EXTRA TREES REGRESSOR
                   |
                   v
          PREDICTED PROPERTY PRICE
                   |
                   v
              FASTAPI RESPONSE
                   |
                   v
        FLUTTER RESULT SCREEN
                   |
                   v
          PRICE DISPLAYED IN PKR
```

### Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Backend | FastAPI |
| API Server | Uvicorn |
| Request Validation | Pydantic |
| Mobile Application | Flutter |
| Mobile Application Language | Dart |
| Development Environment | VS Code |

---

## Exploratory Data Analysis

Before training a Machine Learning model, exploratory data analysis was performed to understand the dataset and identify data quality issues.

The analysis focused on:

### 1. Dataset Inspection

- Dataset dimensions and column names.
- Data types.
- Missing values.
- Duplicate records.
- Unique values in categorical columns.

### 2. Property Distribution

Properties were examined by:

- Property type.
- City.
- Location.
- Area.
- Bedrooms.
- Bathrooms.

### 3. Price Distribution

Property prices were investigated to understand:

- Price distribution.
- Price skewness.
- Unusually expensive properties.
- Suspiciously low prices.
- Differences between property types and locations.

### 4. Area Distribution

Property area was investigated for extreme values and inconsistent units.

### 5. Relationship Analysis

Relationships between property prices and numerical features were explored to understand how property characteristics relate to price.

EDA was important because the original dataset contained inconsistencies that could negatively affect model performance.

---

## Data Cleaning and Preprocessing

Data quality was one of the most important parts of this project.

Rather than simply removing all unusual values, suspicious property listings were investigated and corrections were applied where sufficient evidence was available.

### 1. Filtering Property Listings

The original dataset contained both:

- Properties for sale.
- Properties available for rent.

Only records with the purpose `For Sale` were selected.

This ensured that the target variable represented property sale prices rather than a mixture of sale and rental prices.

### 2. Removing Duplicate Records

Potential duplicate listings were investigated.

Confirmed duplicate and unreliable records were removed to reduce repeated or misleading observations.

### 3. Correcting Suspicious Records

Some records contained inaccurate information about:

- Property area.
- Property price.
- Bedrooms.
- Bathrooms.

Where the original listing provided sufficient evidence, these values were manually corrected.

This process involved investigating suspicious records rather than blindly applying statistical outlier-removal techniques.

### 4. Handling Invalid Prices

Records with zero or negative property prices were removed because they do not represent valid sale prices.

### 5. Area Conversion

The dataset contained property areas expressed in different units.

To maintain consistency, property areas were converted into Marla.

The conversion used:

```python
area_in_marla = Area Size

if Area Type == "Kanal":
    area_in_marla = Area Size * 20
```

The resulting feature was named:

`area_in_marla`

### 6. Handling Invalid Coordinates

Geographical coordinates outside the selected Pakistan coordinate ranges were treated as invalid and replaced with missing values.

This prevented clearly invalid coordinates from being treated as meaningful geographical information.

### 7. Handling Missing Values

Missing values were investigated before selecting an appropriate treatment.

The preprocessing pipeline uses:

| Feature Type | Technique |
|---|---|
| Numerical | Median Imputation |
| Categorical | Most Frequent Imputation |

Median imputation was selected for numerical features because it is less sensitive to extreme values than mean imputation.

### 8. Handling Zero Values

Zero values in bedrooms, bathrooms, and property area were investigated.

Where zero represented missing or invalid information, it was replaced with `NaN` so that the imputation pipeline could handle it.

### 9. Grouping Rare Locations

Some locations appeared very few times in the dataset.

Locations with fewer than 10 records were grouped into a common category named:

`Other`

This reduced the number of extremely rare categorical values.

### 10. Identifying Potential Rental Listings

Although the dataset was initially filtered by its purpose column, some potential rental records were identified through patterns in listing URLs.

A URL-based heuristic was used to identify these candidates.

The identified records were saved separately for review before being excluded from the cleaned dataset.

---

## Feature Engineering and Selection

Feature selection was performed to retain the information most relevant to property price prediction.

### Final Input Features

The final model uses eight input features:

| Feature | Description | Type |
|---|---|---|
| `property_type` | Type of property | Categorical |
| `city` | City where the property is located | Categorical |
| `location_grouped` | Property location after rare-location grouping | Categorical |
| `latitude` | Property latitude | Numerical |
| `longitude` | Property longitude | Numerical |
| `bedrooms` | Number of bedrooms | Numerical |
| `baths` | Number of bathrooms | Numerical |
| `area_in_marla` | Property area converted into Marla | Numerical |

### Target Variable

The target variable is:

`price`

The model learns relationships between the eight input features and the historical property sale price.

### Why These Features?

- **Property type:** Different property types have different pricing patterns.
- **City:** Property prices vary across cities.
- **Location:** Locality can strongly influence property value.
- **Latitude and longitude:** Geographical position provides additional location information.
- **Bedrooms and bathrooms:** These features provide information about property size and layout.
- **Area:** Property area is an important characteristic associated with property price.

### Features Not Included

Some original dataset columns were not included in the final feature set.

Examples include agent and agency information, listing URLs, and original area representation columns.

The final model focuses on the eight selected features rather than using every available column.

---

## Machine Learning Experiments

Several regression algorithms and approaches were investigated during development.

The purpose of these experiments was to understand model performance, compare different approaches, and identify a suitable algorithm for the final application.

### 1. Linear Regression

Linear Regression was explored as a baseline model.

It helped establish an initial understanding of the relationship between the selected property features and sale prices.

Additional experiments included:

- Target transformation.
- Polynomial features.
- Feature preprocessing.
- Residual analysis.

### 2. Polynomial Regression

Polynomial Regression was investigated to capture nonlinear relationships between input features and property prices.

Different polynomial degrees were compared using validation performance.

The experiments showed that increasing polynomial complexity could improve performance up to a point, but excessive complexity could lead to overfitting.

### 3. Decision Tree Regressor

Decision Trees were investigated to model nonlinear relationships and feature interactions.

Experiments included changes to tree complexity and leaf-size settings.

### 4. Random Forest Regressor

Random Forest was explored as an ensemble learning method.

Hyperparameter experiments were performed to investigate how model configuration affects prediction performance.

### 5. Gradient Boosting

Gradient Boosting approaches were also investigated.

The experiments included:

- Gradient Boosting Regressor.
- Histogram-based Gradient Boosting.

These models were explored to evaluate alternative ensemble learning strategies.

### 6. Extra Trees Regressor

Extra Trees was investigated as another tree-based ensemble approach.

Further experiments included hyperparameter tuning and evaluation of its prediction errors.

The final model selected for the application is an Extra Trees Regressor.

---

## Final Model

The final model is an **Extra Trees Regressor** from Scikit-learn.

Extra Trees is an ensemble learning algorithm that combines predictions from multiple randomized decision trees.

Instead of relying on a single decision tree, the model uses an ensemble of trees to produce predictions.

### Final Hyperparameters

The final model uses the following configuration:

| Hyperparameter | Value |
|---|---:|
| `n_estimators` | 100 |
| `max_depth` | 40 |
| `min_samples_split` | 5 |
| `min_samples_leaf` | 1 |
| `max_features` | 1.0 |
| `bootstrap` | False |
| `random_state` | 42 |
| `n_jobs` | -1 |

### Why Use a Pipeline?

The preprocessing transformations and trained model are combined into one Scikit-learn Pipeline.

```python
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", ExtraTreesRegressor(
        n_estimators=100,
        max_depth=40,
        min_samples_split=5,
        min_samples_leaf=1,
        max_features=1.0,
        bootstrap=False,
        random_state=42,
        n_jobs=-1
    ))
])
```

This approach has several advantages:

- Preprocessing and prediction remain consistent.
- The same transformations are applied during training and inference.
- The complete pipeline can be saved as a single model artifact.
- The backend does not need to recreate preprocessing manually.

### Model Serialization

The complete trained pipeline is saved using Joblib:

```python
joblib.dump(
    pipeline,
    "models/final_extra_trees_model.joblib"
)
```

The saved pipeline is subsequently loaded by the FastAPI application.

---

## Model Evaluation

The dataset is divided into three subsets:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 70% | Train the model |
| Validation | 15% | Evaluate model performance during development |
| Testing | 15% | Final performance evaluation |

A fixed random state of 42 is used to make the split reproducible.

Stratification is performed using a combination of city and five price categories. This helps distribute different city and price groups across the datasets.

### Evaluation Metrics

The model is evaluated using four regression metrics.

**1. Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted prices.

A lower MAE indicates smaller average prediction errors.

**2. Mean Squared Error (MSE)**

MSE calculates the average squared prediction error.

Larger errors receive a greater penalty because the differences are squared.

**3. Root Mean Squared Error (RMSE)**

RMSE is the square root of MSE.

It expresses prediction error in the same unit as the target variable, which is PKR.

**4. R² Score**

R² measures how much of the variation in the target variable is explained by the model.

A higher R² generally indicates a better fit, although it should be considered alongside MAE and RMSE.

### Previously Reported Final Results

The following results were reported during development and should be checked against the generated evaluation CSV before being treated as the definitive published figures.

| Metric | Previously Reported Result |
|---|---:|
| R² | 0.8262 |
| MAE | Approximately PKR 4.49 million |
| RMSE | Approximately PKR 16.46 million |

The training script generates a separate evaluation record for training, validation, and testing.

The complete evaluation results are saved in:

`data/processed/final_extra_trees_results.csv`

Test predictions are saved in:

`data/processed/final_extra_trees_test_predictions.csv`

---

## Backend Development with FastAPI

FastAPI provides the REST API used to communicate with the trained Machine Learning model.

The API loads the saved pipeline when the application starts.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks whether the API is running |
| GET | `/health` | Checks API and model availability |
| POST | `/predict` | Predicts a property price |

### Prediction Request

The prediction endpoint accepts the following JSON structure:

```json
{
  "property_type": "House",
  "city": "Islamabad",
  "location_grouped": "DHA Defence",
  "latitude": 33.6844,
  "longitude": 73.0479,
  "bedrooms": 5,
  "baths": 5,
  "area_in_marla": 20
}
```

The values above are an illustrative request, not a verified property listing.

### Prediction Response

The API returns a response similar to:

```json
{
  "predicted_price": 29871905.61,
  "currency": "PKR"
}
```

The numerical result is illustrative.

### Request Validation

Pydantic is used to validate incoming property information.

For example:

- Bedrooms must be zero or greater.
- Bathrooms must be zero or greater.
- Property area must be greater than zero.

This helps prevent invalid input from reaching the prediction pipeline.

---

## Flutter Android Application

A Flutter application provides the user interface for interacting with the prediction API.

Instead of requiring users to send JSON requests manually, the mobile application provides a graphical interface for entering property details.

### Main Application Features

The application includes:

- Home screen.
- Property information form.
- Property type selection.
- City and location selection.
- Bedroom and bathroom inputs.
- Property area input.
- Form validation.
- API communication.
- Loading state while requesting a prediction.
- Prediction result screen.
- Property price formatting in PKR.

### Application Structure

The Flutter application separates its responsibilities into different folders.

| Folder | Responsibility |
|---|---|
| `config/` | Application configuration, routes, and theme |
| `controllers/` | Screen and form logic |
| `data/` | Property locations and selection options |
| `models/` | Property and prediction data models |
| `screens/` | Application screens |
| `services/` | API communication |
| `utils/` | Formatting and validation |
| `widgets/` | Reusable UI components |

### Flutter and FastAPI Integration

The Flutter application sends property information to the backend through an HTTP POST request.

The backend validates the information, passes it to the saved Machine Learning pipeline, and returns the predicted price.

The Flutter application then displays the returned prediction to the user.

During local development, the Android application and backend can communicate over the same Wi-Fi network using the computer's local IP address.

---

## Project Structure

The main project structure is organized as follows:

```text
house_price_prediction/
│
├── data/
│   ├── raw/
│   │   ├── zameen-property-data.csv
│   │   └── zameen-updated.csv
│   │
│   └── processed/
│       ├── cleaned_data.csv
│       ├── final_extra_trees_results.csv
│       ├── final_extra_trees_test_predictions.csv
│       └── evaluation and analysis reports
│
├── models/
│   └── final_extra_trees_model.joblib
│
├── notebooks/
│   ├── linear_regression.py
│   ├── polynomial_regression.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   ├── gradient_boosting.py
│   ├── hist_gradient_boosting.py
│   ├── extra_tree_regressor.py
│   ├── cross_validation.py
│   ├── grid_search.py
│   ├── model_comparison.py
│   └── evaluation and error analysis scripts
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── scraper.py
│
├── flutter_app/
│   └── house_price_prediction_app/
│       ├── lib/
│       │   ├── config/
│       │   ├── controllers/
│       │   ├── data/
│       │   ├── models/
│       │   ├── screens/
│       │   ├── services/
│       │   ├── utils/
│       │   └── widgets/
│       │
│       ├── android/
│       ├── web/
│       └── test/
│
├── api.py
├── requirements.txt
├── README.md
├── .gitignore
└── start_api.bat
```

Some generated build directories, local environment files, and intermediate experimental outputs are intentionally omitted from this simplified representation.

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd house_price_prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Model

The backend expects the trained model at:

```text
models/final_extra_trees_model.joblib
```

Make sure the model artifact is available before starting the API.

### 5. Start the Backend

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

The backend will be available locally at:

```text
http://127.0.0.1:8000
```

### 6. Open API Documentation

FastAPI automatically provides interactive API documentation.

```text
http://127.0.0.1:8000/docs
```

Use this page to inspect the endpoints and test prediction requests.

---

## Running the Flutter Application

### 1. Navigate to the Flutter Project

```bash
cd flutter_app/house_price_prediction_app
```

### 2. Install Flutter Dependencies

```bash
flutter pub get
```

### 3. Configure the API Address

For an Android device connected to the same Wi-Fi network as the computer, use the computer's local network IP address.

For example:

```bash
flutter run --dart-define=API_BASE_URL=http://192.168.1.14:8000
```

Replace the example IP address with the actual address of the computer running FastAPI.

Make sure:

- The FastAPI backend is running.
- Both devices are connected to the same Wi-Fi network.
- The firewall permits the backend connection.
- The API base URL is correct.

### 4. Build an Android APK

```bash
flutter build apk --release
```

The generated APK is normally located at:

```text
build/app/outputs/flutter-apk/app-release.apk
```

---

## Limitations

This project has several limitations that should be considered when interpreting its predictions.

### 1. Historical Dataset

The model uses historical property listings from 2018 and 2019.

Property prices may have changed considerably since then, so predictions may not reflect current market values.

### 2. Dataset Coverage

The quality of predictions depends on the cities, locations, property types, and price ranges represented in the historical dataset.

### 3. Listing Data Quality

Online property listings can contain incorrect, incomplete, duplicated, or misleading information.

Although suspicious records were investigated and corrected where possible, some inaccuracies may remain.

### 4. Prediction Uncertainty

A Machine Learning prediction is an estimate, not a professional property valuation or guaranteed selling price.

### 5. Local Development Backend

The current mobile application can communicate with a locally running FastAPI server. Public deployment requires a hosted backend with a suitable HTTPS configuration.

---

## Future Improvements

Potential improvements include:

- Updating the dataset with more recent property listings.
- Evaluating model performance on newer, independently collected data.
- Improving location-level information.
- Investigating prediction errors for different cities and property types.
- Adding additional property features where reliable data is available.
- Deploying the FastAPI backend to a cloud platform.
- Improving the mobile application's user experience.
- Adding automated model monitoring and retraining workflows.
- Comparing future models against the current Extra Trees baseline.

---

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow, from historical real estate data analysis to a working mobile application.

It combines data preprocessing, feature engineering, regression experiments, model evaluation, API development, and Flutter integration into one application.

The project also demonstrates why developing a useful Machine Learning solution involves much more than selecting an algorithm: data quality, feature selection, evaluation, deployment, and application integration are all important parts of the process.

**Built with Python, Scikit-learn, FastAPI, and Flutter.**
