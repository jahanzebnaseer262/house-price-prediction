
# External Evaluation Report
## House Price Prediction Model

### 1. Project Overview

This project predicts residential property prices in Pakistan using machine learning.

The final model is an Extra Trees Regressor saved as a complete Scikit-learn pipeline.

### 2. Model Information

- Model: Extra Trees Regressor
- Number of estimators: 100
- Maximum depth: 40
- Minimum samples split: 5
- Minimum samples leaf: 1
- Maximum features: 1.0
- Random state: 42

### 3. External Dataset

- Number of records: 10
- Property type: House
- Locations:
  - Askari-13, Rawalpindi
  - G-9/1, Islamabad
  - I-10/2, Islamabad
- Historical prices and listing dates have not been independently verified.
- Parent-sector coordinates were used for G-9/1 and I-10/2.

### 4. External Evaluation Results

| Metric | Result |
|---|---:|
| MAE | PKR 3,603,682.63 |
| MSE | 14,581,318,736,223.83 |
| RMSE | PKR 3,818,549.30 |
| MAPE | 14.86% |

### 5. Location-wise Performance

| Location | Records | Average Percentage Error |
|---|---:|---:|
| Askari-13 | 3 | 17.02% |
| G-9/1 | 4 | 6.87% |
| I-10/2 | 3 | 23.36% |

### 6. Observations

- G-9/1 produced the lowest average percentage error.
- I-10/2 showed higher prediction errors.
- Identical input features produced identical predictions in some cases.
- The model completed predictions successfully using the saved pipeline.

### 7. Limitations

- The external dataset contains only 10 records.
- Historical listing prices and dates are unverified.
- Some location coordinates are approximations.
- These results should be considered preliminary rather than conclusive evidence of generalization.

### 8. Conclusion

The model successfully generated predictions for all 10 external records.

The preliminary MAPE was 14.86%, with an MAE of approximately PKR 3.60 million.

Further evaluation using a larger, independently verified external dataset is required before making strong claims about real-world prediction accuracy.
