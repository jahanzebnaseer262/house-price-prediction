# GharKiKeemat — Pakistan House Price Prediction

An end-to-end Machine Learning project that estimates residential property prices across Pakistan using historical property listing data from 2018 and 2019.

The project combines data analysis, data cleaning, feature engineering, machine learning, model evaluation, FastAPI development, ONNX model conversion, and a Flutter Android application.

**The Android application performs predictions locally using ONNX Runtime. It does not require an internet connection or a running FastAPI server to estimate property prices.**

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Application Screenshots](#application-screenshots)
3. [Dataset and Data Source](#dataset-and-data-source)
4. [Project Objectives](#project-objectives)
5. [Data Cleaning and Preprocessing](#data-cleaning-and-preprocessing)
6. [Feature Engineering](#feature-engineering)
7. [Model Experiments and Selection](#model-experiments-and-selection)
8. [Final Model and Evaluation](#final-model-and-evaluation)
9. [Application Architecture](#application-architecture)
10. [ONNX Conversion and Offline Predictions](#onnx-conversion-and-offline-predictions)
11. [Flutter Android Application](#flutter-android-application)
12. [Deployment Challenges and Technical Decisions](#deployment-challenges-and-technical-decisions)
13. [Project Structure](#project-structure)
14. [Installation and Setup](#installation-and-setup)
15. [Running the Application](#running-the-application)
16. [Limitations](#limitations)
17. [Future Improvements](#future-improvements)

---

## Project Overview

Real estate prices vary depending on property type, city, location, area, bedrooms, bathrooms, and geographical position. This project explores how Machine Learning can estimate property prices from historical real estate listings.

The development process included:

- Inspecting and analyzing historical property data.
- Performing exploratory data analysis (EDA).
- Cleaning inaccurate, duplicate, incomplete, and suspicious records.
- Engineering relevant features.
- Experimenting with multiple regression algorithms.
- Selecting and evaluating an Extra Trees Regressor.
- Developing a FastAPI backend.
- Converting the trained pipeline into ONNX format.
- Integrating the ONNX model into a Flutter Android application.
- Implementing offline property price predictions.

---

## Application Screenshots

### 1. Home Screen

The home screen introduces GharKiKeemat and provides access to the property price prediction feature.

![GharKiKeemat home screen](docs/images/home-screen.webp)

### 2. Property Details

Users enter the property type, city, location, bedrooms, bathrooms, and property area.

![Property details form](docs/images/property-details.webp)

### 3. Prediction Loading

The application displays a loading indicator while ONNX Runtime performs inference locally on the Android device.

![Prediction loading screen](docs/images/prediction-loading.webp)

### 4. Prediction Result

The application displays the estimated price in PKR, Crore, and Lakh, together with the submitted property details.

![Property price prediction result](docs/images/prediction-result.webp)

**Offline verification:** The screenshots were captured with airplane mode enabled. The application successfully generated and displayed a prediction without an internet connection.

## How to Use the Android App

### 1. Install and open GharKiKeemat

Install the Android APK on your device and open the application. The ONNX model is bundled with the app, so no separate model download or backend setup is needed.

### 2. Start a prediction

On the home screen, tap **Predict Property Price**.

### 3. Enter the property details

Complete the property form:

1. **Property type:** Select the property type, such as House or Flat.
2. **City:** Select the city where the property is located.
3. **Location:** Select a location available for that city. Select the city before choosing a location.
4. **Bedrooms:** Enter the number of bedrooms.
5. **Bathrooms:** Enter the number of bathrooms.
6. **Property area:** Enter the area in Marla. The app also shows **1 Kanal = 20 Marla**.

Review the details and tap **Predict Price**.

### 4. View the estimate

The app displays the estimated price in Pakistani Rupees (PKR), including a Crore/Lakh representation, together with a summary of the property details. This is a Machine Learning estimate, not a guaranteed sale price or professional valuation.

### 5. Make another prediction

Tap **Predict Another Property** to enter another property's details, or **Back to Home** to return to the home screen.

### Does the app need internet access?

**No.** The Android app runs the ONNX model directly on the device. After installing the APK, predictions can be made with Wi-Fi and mobile data turned off, including in airplane mode. The screenshots above show a successful prediction during airplane-mode testing.

---

---

## Dataset and Data Source

The dataset is based on historical property listings published on [Zameen.com](https://www.zameen.com/). It contains historical records from 2018 and 2019; it is not a live connection to Zameen.com.

The original dataset contained approximately **168,446 records**, including properties listed for sale and rent.

Dataset files used in the project:

| File | Description |
|---|---|
| `zameen-property-data.csv` | Original property dataset |
| `zameen-updated.csv` | Dataset used in the preprocessing workflow |

The project focuses on properties listed **For Sale** because the target variable is the sale price.

### Dataset considerations

Property prices can change substantially over time due to inflation, economic conditions, development, demand, and other market factors. Predictions are estimates based on historical patterns learned from the 2018–2019 data, not guaranteed present-day market valuations.

---

## Project Objectives

1. Understand the characteristics and distribution of historical Pakistani property listings.
2. Identify and handle missing, incorrect, duplicate, and suspicious records.
3. Investigate relationships between property characteristics and prices.
4. Compare different Machine Learning regression algorithms.
5. Develop and evaluate a property price prediction model.
6. Develop a REST API using FastAPI.
7. Convert the trained model into ONNX format.
8. Integrate the model into a Flutter Android application.
9. Enable offline property price predictions.

---

## Data Cleaning and Preprocessing

Data quality was a major part of the project. Suspicious records were investigated rather than automatically removing every unusual value.

The preprocessing workflow included:

1. **Filtering listings:** Selected records with the purpose `For Sale`.
2. **Removing duplicates:** Investigated and removed confirmed duplicate and unreliable records.
3. **Investigating suspicious records:** Reviewed unusual prices, areas, bedrooms, and bathrooms, correcting records where sufficient evidence was available.
4. **Invalid prices:** Removed records with zero or negative prices.
5. **Area conversion:** Converted Kanal to Marla using `1 Kanal = 20 Marla`.
6. **Invalid coordinates:** Treated coordinates outside the selected Pakistan geographical ranges as invalid.
7. **Missing values:** Used median imputation for numerical features and most-frequent imputation for categorical features.
8. **Zero values:** Replaced zero values with missing values where they represented invalid or unavailable information.
9. **Rare locations:** Grouped locations with fewer than 10 records into `Other`.
10. **Potential rental listings:** Used URL patterns to identify potential rental candidates, saved them separately for review, and excluded the identified candidates from the cleaned dataset.

The preprocessing pipeline uses:

| Feature type | Technique |
|---|---|
| Numerical | Median imputation and MinMaxScaler |
| Categorical | Most-frequent imputation and OneHotEncoder |

---

## Feature Engineering

The final model uses eight input features:

| Feature | Description | Type |
|---|---|---|
| `property_type` | Type of property | Categorical |
| `city` | Property city | Categorical |
| `location_grouped` | Location after rare-category grouping | Categorical |
| `latitude` | Property latitude | Numerical |
| `longitude` | Property longitude | Numerical |
| `bedrooms` | Number of bedrooms | Numerical |
| `baths` | Number of bathrooms | Numerical |
| `area_in_marla` | Property area in Marla | Numerical |

The target variable is `price`.

The preprocessing transformations are part of the saved Scikit-learn pipeline so that the same transformations are applied during model inference.

---

## Model Experiments and Selection

Several regression approaches were explored:

- **Linear Regression:** Used as a baseline, with additional target transformation and residual-analysis experiments.
- **Polynomial Regression:** Investigated to capture nonlinear relationships.
- **Decision Tree Regressor:** Explored for nonlinear relationships and feature interactions.
- **Random Forest Regressor:** Evaluated as an ensemble of decision trees.
- **Gradient Boosting:** Experiments included Gradient Boosting Regressor and Histogram-based Gradient Boosting.
- **Extra Trees Regressor:** Tuned and evaluated as the final model.

### Final model

The selected model is an **Extra Trees Regressor** with the following configuration:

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

The preprocessing steps and estimator are combined into one Scikit-learn Pipeline and saved using Joblib:

```python
joblib.dump(
    pipeline,
    "models/final_extra_trees_model.joblib"
)
```

---

## Final Model and Evaluation

The dataset was divided into three subsets:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 70% | Train the model |
| Validation | 15% | Model development and selection |
| Testing | 15% | Final evaluation |

A fixed random state of 42 was used. Stratification used a combination of city and price categories.

### Evaluation metrics

- **MAE:** Average absolute difference between actual and predicted prices.
- **MSE:** Average squared prediction error.
- **RMSE:** Square root of MSE, expressed in the target's units.
- **R²:** Measures the proportion of target variation explained by the model.

### Previously reported test results

| Metric | Result |
|---|---:|
| R² | 0.8262 |
| MAE | Approximately PKR 4.49 million |
| RMSE | Approximately PKR 16.46 million |

These are the results previously reported during development. Consult the evaluation CSV for the definitive figures before publishing them as final.

Evaluation files:

```text
data/processed/final_extra_trees_results.csv
data/processed/final_extra_trees_test_predictions.csv
```

---

## Application Architecture

### Current Android architecture

The Android application now performs inference locally:

```text
                 USER
                   |
                   v
          FLUTTER ANDROID APP
                   |
                   v
           PROPERTY DETAILS
                   |
                   v
        ONNX PREDICTION SERVICE
                   |
                   v
             ONNX RUNTIME
                   |
                   v
              ONNX MODEL
                   |
                   v
        PREDICTED PROPERTY PRICE
                   |
                   v
             RESULT SCREEN
```

The ONNX model is bundled with the Flutter application. The Android prediction workflow does not send a request to FastAPI.

### Original FastAPI architecture

The project also retains the original backend implementation:

```text
FLUTTER CLIENT
      |
      v
  FASTAPI API
      |
      v
REQUEST VALIDATION
      |
      v
JOBLIB MODEL PIPELINE
      |
      v
EXTRA TREES REGRESSOR
      |
      v
PREDICTED PRICE
```

FastAPI and the Joblib model remain in the repository as an optional backend implementation. They are not required for the current Android offline prediction workflow.

---

## ONNX Conversion and Offline Predictions

The original trained pipeline was saved as a Joblib artifact and depended on Python and Scikit-learn. To run inference inside Flutter without embedding a Python environment, the pipeline was converted to ONNX format.

The converted model is:

```text
models/house_price_model.onnx
```

The original Joblib model was preserved.

### Conversion verification

The ONNX model was tested against the original Scikit-learn pipeline using multiple prediction examples. The predictions were nearly identical, with differences of approximately PKR 0.38 to PKR 6.61 in the parity tests.

### Flutter integration

The Flutter application uses:

- `flutter_onnxruntime`
- ONNX Runtime
- The model bundled at `assets/models/house_price_model.onnx`

The prediction service:

1. Loads the ONNX model.
2. Converts property details into the required input tensors.
3. Runs inference through ONNX Runtime.
4. Reads the predicted price.
5. Returns the prediction to the Flutter application.
6. Releases input and output tensors after inference.

### Offline functionality

The ONNX model is included inside the Android application package. The device does not need to download the model or contact a remote server to make a prediction.

**Offline testing was successful with airplane mode enabled.** The application accepted property details, executed the model locally, and displayed the estimated price.

Android predictions therefore do not require:

- An active internet connection.
- A running FastAPI server.
- A cloud-hosted Machine Learning model.
- A remote prediction API.

---

## Flutter Android Application

The Flutter application provides the interface for entering property information and viewing predictions.

### Main features

- Home screen.
- Property details form.
- Property type selection.
- City and city-specific location selection.
- Bedroom and bathroom inputs.
- Property area input.
- Form validation.
- Local ONNX inference.
- Loading indicator.
- Prediction result screen.
- Price formatting in PKR, Crore, and Lakh.
- Offline prediction support.

### Prediction workflow

1. Open GharKiKeemat.
2. Select **Predict Property Price**.
3. Enter the property details.
4. Submit the form.
5. The ONNX model runs locally on the Android device.
6. View the estimated price and property summary.

---

## Deployment Challenges and Technical Decisions

Several deployment approaches were investigated. The following challenges influenced the final architecture.

### 1. Render deployment

The initial plan was to deploy the FastAPI backend on Render and have the Flutter application send prediction requests to it.

During setup, the free hosting option presented a payment-card requirement. Since the project was intended to use free hosting without providing card details, this approach was not pursued.

### 2. SnapDeploy backend deployment

SnapDeploy was investigated as an alternative for hosting FastAPI.

The free configuration offered limited resources, including 512 MB of memory. The backend deployment encountered a process termination with exit code `137`.

This indicated that the container was terminated, likely because the available memory was insufficient for the application. The original Scikit-learn model and its Python dependencies required more memory than the free configuration could reliably provide.

The free backend deployment was therefore not a suitable solution for the project.

### 3. Why Android predictions were moved away from FastAPI

Rather than continuing to depend on a remote server, the trained pipeline was converted to ONNX and integrated directly into Flutter.

This decision provided:

- No backend hosting requirement for Android predictions.
- No API latency during prediction.
- No dependency on internet connectivity.
- No need to keep a cloud server running.
- On-device inference.

FastAPI remains in the repository, but the current Android application uses local ONNX inference.

### 4. Flutter Web and Netlify investigation

A Flutter web release build completed successfully, and hosting the static web application on Netlify was considered.

However, browser-based ONNX inference caused significant problems during local Chrome testing.

The ONNX model was approximately 104 MB. The browser also needed to load ONNX Runtime's WebAssembly components and execute the model.

During testing:

- The ONNX model downloaded successfully.
- ONNX Runtime WebAssembly files loaded.
- Browser memory usage became very high during inference.
- The Chrome tab became unresponsive.
- A reliable web prediction result could not be obtained.

The browser-side inference approach was therefore not adopted.

**This was a browser inference performance and memory issue observed during local testing, not proof that Netlify itself cannot host Flutter web files.** Netlify can host static Flutter web builds, but the browser prediction workload remained unresolved.

The project consequently prioritized the Android application, where local ONNX inference was successfully tested.

### 5. Android release APK crash

The debug APK initially worked, but the release APK crashed when ONNX Runtime attempted to execute a prediction.

Logcat showed a native JNI error:

```text
JNI DETECTED ERROR IN APPLICATION:
java_class == null
in call to GetMethodID
```

The investigation identified R8 code shrinking and obfuscation as the likely cause: ONNX Runtime's Java classes and members, which are accessed through JNI, were being renamed or modified.

The issue was addressed by adding the following ProGuard rule:

```proguard
-keep class ai.onnxruntime.** { *; }
```

The rule was included in the Android release build configuration. After rebuilding and installing the release APK, predictions worked successfully.

This demonstrated that Android libraries using JNI or reflection may require explicit R8/ProGuard keep rules.

---

## Project Structure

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
│       └── final_extra_trees_test_predictions.csv
│
├── models/
│   ├── final_extra_trees_model.joblib
│   └── house_price_model.onnx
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
│   └── model_comparison.py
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
│       ├── assets/
│       │   └── models/
│       │       └── house_price_model.onnx
│       ├── lib/
│       │   ├── config/
│       │   ├── controllers/
│       │   ├── data/
│       │   ├── models/
│       │   ├── screens/
│       │   ├── services/
│       │   ├── utils/
│       │   └── widgets/
│       ├── android/
│       ├── web/
│       └── test/
│
├── docs/
│   └── images/
│       ├── home-screen.webp
│       ├── property-details.webp
│       ├── prediction-loading.webp
│       └── prediction-result.webp
│
├── api.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── start_api.bat
```

Generated build directories, local environment files, and intermediate experimental outputs are intentionally omitted.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd house_price_prediction
```

### 2. Create a Python virtual environment

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the original model

The optional FastAPI backend expects:

```text
models/final_extra_trees_model.joblib
```

The Android application uses the ONNX model bundled in the Flutter assets.

### 5. Install Flutter dependencies

```bash
cd flutter_app/house_price_prediction_app
flutter pub get
```

---

## Running the Application

### Android application

Connect an Android device or start an emulator.

Build the release APK:

```bash
flutter build apk --release
```

The generated APK is normally located at:

```text
build/app/outputs/flutter-apk/app-release.apk
```

Install the APK on an Android device and open GharKiKeemat.

**No FastAPI server or internet connection is required for Android price predictions.**

### Optional FastAPI backend

The original FastAPI backend can still be run separately from the repository root:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

API address:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Available endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Checks whether the API is running |
| GET | `/health` | Checks API and model availability |
| POST | `/predict` | Predicts a property price |

The optional API uses the original Joblib pipeline. It is separate from the Android application's current ONNX inference workflow.

---

## Limitations

1. **Historical data:** The model uses 2018–2019 listings, so predictions may not reflect current market prices.
2. **Dataset coverage:** Prediction quality depends on the cities, locations, property types, and price ranges represented in the training data.
3. **Listing quality:** Some inaccurate or misleading information may remain in historical listings.
4. **Prediction uncertainty:** The model provides an estimate, not a professional valuation or guaranteed selling price.
5. **Web inference:** Browser-based ONNX inference was not adopted because of memory and performance issues observed during testing.
6. **Model freshness:** The model should be evaluated using newer, independently collected listings before being relied upon for current market estimates.

---

## Future Improvements

- Collect more recent property listing data.
- Evaluate model performance on newer datasets.
- Improve location-level information.
- Investigate prediction errors across cities and property types.
- Compare future models against the current Extra Trees baseline.
- Improve the Flutter application's user experience.
- Explore a more memory-efficient web inference solution.
- Deploy the optional FastAPI backend on infrastructure with sufficient memory.
- Implement automated model monitoring and retraining.

---

## Conclusion

GharKiKeemat demonstrates an end-to-end Machine Learning workflow, from historical real estate data analysis to a working Android application.

It combines data cleaning, feature engineering, regression experiments, model evaluation, FastAPI development, ONNX conversion, and Flutter integration.

One of the most important outcomes was moving Android predictions from a remote API to local ONNX inference. This removed the need for backend hosting during prediction and made the application usable without an internet connection.

The project also provided practical experience with deployment constraints, model conversion, Android release optimization, native runtime integration, and debugging.

**Built with Python, Scikit-learn, FastAPI, ONNX Runtime, and Flutter.**
