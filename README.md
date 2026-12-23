# AgriPak Farms – Low-Yield Risk Prediction

## 1. Project Overview

This project was developed as part of the Machine Learning Internship task for AgriPak Farms.

The objective is to build a machine learning model that predicts whether agricultural conditions are associated with low-yield risk.

In Week 1, Logistic Regression was developed as a baseline model. In Week 2, five machine learning models were compared using Stratified 5-Fold Cross-Validation to select a suitable project model.

## 2. Dataset Information

The dataset contains:

- 50,000 records
- 9 input features
- 1 target column: `low_yield_risk`

The target column represents:

- `0` – No low-yield risk
- `1` – Low-yield risk

Input features include region, soil type, crop, rainfall, temperature, fertilizer usage, irrigation usage, weather condition, and days to harvest.

**Note:** The original dataset is kept locally and is not included in this public repository.

## 3. Data Cleaning and Preprocessing

The following cleaning steps were performed:

1. Removed unnecessary spaces from column names.
2. Removed unnecessary spaces from text values.
3. Converted numerical columns into appropriate numeric data types.
4. Checked for missing values.
5. Checked for duplicate records.
6. Verified that the target column contains only binary values (0 and 1).

The original dataset contained no missing values or duplicate records, so no records needed to be removed.

For model preprocessing:

- Numerical features were filled using median imputation.
- Categorical features were filled using most-frequent-value imputation.
- Categorical features were converted using One-Hot Encoding.
- Numerical features were standardized using StandardScaler.

## 4. Train-Test Split

The dataset was divided using:

- Training data: 80% (40,000 records)
- Testing data: 20% (10,000 records)
- Random state: 42
- Stratification: Enabled

Stratification maintains the target-class proportions in both datasets.

The same training and testing datasets were used in Week 1 and Week 2 to ensure a fair model comparison.

## 5. Week 1: Baseline Model – Logistic Regression

Logistic Regression was selected as the baseline classification model.

### Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 91.87% |
| Precision | 88.84% |
| Recall | 87.80% |
| F1-Score | 88.32% |

### Confusion Matrix

```text
[[6114  386]
 [ 427 3073]]
```

The model achieved 91.87% accuracy on the test dataset.

## 6. Week 1: Data Leakage Sanity Check

A correlation check was performed between the encoded input features and the target variable.

The threshold used to flag potentially suspicious features was:

`Absolute correlation > 0.90`

A total of 24 encoded features were checked.

**Result: No feature exceeded the 0.90 correlation threshold.**

The strongest correlations were:

| Feature | Correlation |
|---|---:|
| rainfall_mm | -0.636409 |
| fertilizer_used | -0.334198 |
| irrigation_used | -0.266189 |
| temperature_c | -0.068506 |
| days_to_harvest | 0.002660 |

No feature was flagged by this correlation-based check.

However, this does not guarantee that the dataset is completely free from leakage. Features should also be checked to confirm that they would genuinely be available at the time a prediction is made, particularly `days_to_harvest`.

## 7. Week 2: Model Comparison Using Cross-Validation

The objective of Week 2 was to improve the baseline model by comparing multiple machine learning algorithms using Stratified 5-Fold Cross-Validation.

Five classification models were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. Linear Support Vector Machine (SVM)

### Cross-Validation Results

Stratified 5-Fold Cross-Validation was performed on the training dataset.

The mean and standard deviation were calculated for accuracy, precision, recall, and F1-score.

| Model | CV Accuracy (Mean ± Std) | CV Precision (Mean ± Std) | CV Recall (Mean ± Std) | CV F1 (Mean ± Std) |
|---|---:|---:|---:|---:|
| Logistic Regression | 92.08% ± 0.25% | 89.35% ± 0.33% | 87.85% ± 0.73% | 88.59% ± 0.39% |
| Decision Tree | 88.25% ± 0.42% | 82.94% ± 0.43% | 83.63% ± 1.19% | 83.28% ± 0.68% |
| Random Forest | 91.46% ± 0.27% | 89.12% ± 0.27% | 86.13% ± 0.89% | 87.59% ± 0.46% |
| Gradient Boosting | 91.93% ± 0.24% | 88.86% ± 0.62% | 87.99% ± 0.70% | 88.42% ± 0.34% |
| Linear SVM | 92.10% ± 0.26% | 89.48% ± 0.35% | 87.74% ± 0.75% | 88.60% ± 0.41% |

### Test Set Results

All five models were also evaluated using the same untouched test dataset.

| Model | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 91.87% | 88.84% | 87.80% | 88.32% |
| Decision Tree | 88.14% | 82.45% | 84.00% | 83.22% |
| Random Forest | 91.60% | 89.23% | 86.43% | 87.81% |
| Gradient Boosting | 91.83% | 88.72% | 87.83% | 88.27% |
| Linear SVM | 91.94% | 89.09% | 87.71% | 88.40% |

### Comparison of Cross-Validation and Test Results

The cross-validation and test scores were very close for all five models.

For example, Gradient Boosting achieved an average cross-validation F1-score of 88.42% and a test F1-score of 88.27%.

No major disagreement was observed between the cross-validation and test results. This indicates that the models performed consistently across the training folds and the held-out test dataset.

### Selected Project Model: Gradient Boosting

Gradient Boosting was selected as the project model because it achieved the highest recall among the five models.

Its performance was:

| Metric | Cross-Validation | Test Set |
|---|---:|---:|
| Accuracy | 91.93% | 91.83% |
| Precision | 88.86% | 88.72% |
| Recall | 87.99% | 87.83% |
| F1-Score | 88.42% | 88.27% |

### Reason for Model Selection

In low-yield risk prediction, recall is particularly important because missing a field that actually has low-yield risk could prevent farmers from taking timely action.

- A false negative occurs when the model predicts no risk for a field that actually has low-yield risk.
- A false positive occurs when the model predicts low-yield risk for a field that does not actually have low-yield risk.

Assuming that missing high-risk fields is more costly than conducting some unnecessary inspections, recall was given priority while also considering precision and F1-score.

Gradient Boosting achieved 87.83% test recall and an 88.27% test F1-score, making it a reasonable choice for the project.

### Saved Model and Results

The selected Gradient Boosting pipeline was trained using the complete training dataset and saved as:

`models/gradient_boosting_model.joblib`

The full comparison results are saved in:

`results/model_comparison.csv`

The model comparison script is:

`src/compare_models.py`

The selected model training script is:

`src/save_selected_model.py`

## 8. Project Structure

```text
AgriPak-Low-Yield-Prediction/
│
├── data/
│   ├── crop_data.csv
│   └── processed/
│
├── models/
│   └── gradient_boosting_model.joblib
│
├── results/
│   └── model_comparison.csv
│
├── src/
│   ├── train.py
│   ├── leakage_check.py
│   ├── compare_models.py
│   └── save_selected_model.py
│
├── notebooks/
│
├── README.md
├── LICENSE
├── requirements.txt
└── .gitignore
```

The original dataset and intermediate processed files are stored locally and excluded from the public repository. The selected model and model comparison results are included in the repository.

## 9. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/HadeedHyder/AgriPak-Low-Yield-Prediction.git
cd AgriPak-Low-Yield-Prediction
```

### Step 2: Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Add the dataset

Place the provided dataset inside the `data/` folder with the filename:

`crop_data.csv`

### Step 5: Run the baseline training script

```bash
python src/train.py
```

### Step 6: Run the leakage check

```bash
python src/leakage_check.py
```

### Step 7: Compare five machine learning models

```bash
python src/compare_models.py
```

### Step 8: Train and save the selected model

```bash
python src/save_selected_model.py
```

## 10. Conclusion

In Week 1, Logistic Regression was developed as the baseline model and achieved 91.87% test accuracy with an F1-score of 88.32%.

In Week 2, five machine learning models were compared using Stratified 5-Fold Cross-Validation. Gradient Boosting was selected as the project model because it achieved the highest recall of 87.99% during cross-validation and 87.83% on the test dataset.

The comparison showed consistent performance between cross-validation and test results. The selected model and complete comparison results have been saved for future project development.

### Week 2 Submission Summary

I completed Week 2 of the AgriPak Farms Machine Learning Internship by comparing five machine learning models using Stratified 5-Fold Cross-Validation. I selected Gradient Boosting because it achieved the highest recall of 87.99% in cross-validation and 87.83% on the test dataset, with 91.83% test accuracy and an 88.27% F1-score. The complete comparison results and saved model are available in this GitHub repository.
---

## 11. Week 4: Unsupervised Learning & Customer Segmentation

### Project Overview

In Week 4, I performed customer segmentation using unsupervised machine learning techniques on the Credit Card Dataset for Clustering.

The dataset contains 8,950 customer records and 18 original columns. After removing the customer ID, 17 numerical features were used for clustering.

### Data Preprocessing

- Loaded and explored the credit card dataset.
- Removed the `CUST_ID` column because it is an identifier, not a behavioural feature.
- Handled missing values in `CREDIT_LIMIT` and `MINIMUM_PAYMENTS` using median imputation.
- Applied `StandardScaler` to standardize numerical features.

### K-Means Clustering

- Tested K-Means clustering for values of k from 2 to 10.
- Used the Elbow Method and Silhouette Scores to evaluate the number of clusters.
- Selected **3 clusters** because k=3 achieved the highest Silhouette Score of 0.2510.
- Analyzed cluster profiles using feature averages and a heatmap.

### Customer Segments

The three clusters revealed different customer behaviours:

| Cluster | Customers | Interpretation |
|---|---:|---|
| 0 | 1,275 | High-spending and frequent purchasers |
| 1 | 6,114 | Low-spending and less active customers |
| 2 | 1,561 | Customers with high cash advance usage |

### Hierarchical Clustering

Applied Agglomerative Hierarchical Clustering using Ward linkage on a random sample of 300 customers.

Created a dendrogram to visualize customer group relationships and compared hierarchical clustering results with K-Means using a cross-tabulation.

### Key Learning and Business Value

This task demonstrated how unsupervised learning can discover customer behaviour patterns without predefined labels.

The identified segments can support:
- Loyalty rewards for frequent and high-spending customers.
- Targeted promotions for less active customers.
- Monitoring and understanding cash advance usage.
- More personalized customer services.

### Notebook

The complete implementation, visualizations, cluster analysis, and algorithm comparison are available in:

`notebooks/week4_clustering.ipynb`

### Dataset

Credit Card Dataset for Clustering:

https://www.kaggle.com/datasets/arjunbhasin2013/ccdata
