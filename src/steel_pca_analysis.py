
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "steel_industry")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA AND SAVED BASELINE MODEL
# --------------------------------------------------

X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))

y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze()
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()

baseline_path = os.path.join(
    MODELS_DIR,
    "steel_baseline_model.joblib"
)

baseline_model = joblib.load(baseline_path)

print("=" * 55)
print("PCA ANALYSIS - STEEL INDUSTRY ENERGY DATA")
print("=" * 55)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# --------------------------------------------------
# 3. TRANSFORM FEATURES USING TRAINED PREPROCESSOR
# --------------------------------------------------

# Reuse the preprocessor fitted on training data.
preprocessor = baseline_model.named_steps["preprocessor"]

X_train_processed = preprocessor.transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Convert sparse matrices into dense arrays if necessary.
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

print("\nFeatures after encoding:", X_train_processed.shape[1])


# --------------------------------------------------
# 4. STANDARDIZE FEATURES
# --------------------------------------------------

scaler = StandardScaler()

# Fit only on training data.
X_train_scaled = scaler.fit_transform(X_train_processed)

# Transform test data using the same scaler.
X_test_scaled = scaler.transform(X_test_processed)

print("Standardization completed.")


# --------------------------------------------------
# 5. APPLY PCA USING ALL COMPONENTS
# --------------------------------------------------

pca = PCA()

# Fit PCA only on training data.
X_train_pca = pca.fit_transform(X_train_scaled)

# Transform test data.
X_test_pca = pca.transform(X_test_scaled)

explained_variance = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(explained_variance)

print("\nTotal PCA components:", pca.n_components_)


# --------------------------------------------------
# 6. SCREE PLOT
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(explained_variance) + 1),
    explained_variance,
    marker="o"
)

plt.title("PCA Scree Plot")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.grid(True)

plt.savefig(
    os.path.join(RESULTS_DIR, "steel_pca_scree_plot.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Scree plot saved.")


# --------------------------------------------------
# 7. CUMULATIVE EXPLAINED VARIANCE PLOT
# --------------------------------------------------

n_95 = np.argmax(cumulative_variance >= 0.95) + 1

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

plt.axhline(
    y=0.95,
    linestyle="--",
    label="95% Variance"
)

plt.axvline(
    x=n_95,
    linestyle="--",
    label=f"{n_95} Components"
)

plt.title("Cumulative Explained Variance")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(RESULTS_DIR, "steel_pca_cumulative_variance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nComponents needed for 95% variance:", n_95)
print(
    "Variance retained:",
    round(cumulative_variance[n_95 - 1] * 100, 2),
    "%"
)


# --------------------------------------------------
# 8. TRAIN RANDOM FOREST WITH 3 PCA COMPONENTS
# --------------------------------------------------

X_train_3 = X_train_pca[:, :3]
X_test_3 = X_test_pca[:, :3]

rf_3 = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_3.fit(X_train_3, y_train)

predictions_3 = rf_3.predict(X_test_3)

rmse_3 = np.sqrt(mean_squared_error(y_test, predictions_3))
r2_3 = r2_score(y_test, predictions_3)


# --------------------------------------------------
# 9. TRAIN RANDOM FOREST WITH 95% VARIANCE COMPONENTS
# --------------------------------------------------

X_train_95 = X_train_pca[:, :n_95]
X_test_95 = X_test_pca[:, :n_95]

rf_95 = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_95.fit(X_train_95, y_train)

predictions_95 = rf_95.predict(X_test_95)

rmse_95 = np.sqrt(mean_squared_error(y_test, predictions_95))
r2_95 = r2_score(y_test, predictions_95)


# --------------------------------------------------
# 10. EVALUATE BASELINE MODEL
# --------------------------------------------------

baseline_predictions = baseline_model.predict(X_test)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

baseline_r2 = r2_score(y_test, baseline_predictions)


# --------------------------------------------------
# 11. COMPARE ALL THREE MODEL VERSIONS
# --------------------------------------------------

comparison = pd.DataFrame([
    {
        "Model": "Baseline Random Forest",
        "Components": X_train_processed.shape[1],
        "Test RMSE": baseline_rmse,
        "Test R2": baseline_r2
    },
    {
        "Model": "Random Forest with 3 PCA Components",
        "Components": 3,
        "Test RMSE": rmse_3,
        "Test R2": r2_3
    },
    {
        "Model": "Random Forest with 95% PCA Variance",
        "Components": n_95,
        "Test RMSE": rmse_95,
        "Test R2": r2_95
    }
])

comparison.to_csv(
    os.path.join(RESULTS_DIR, "steel_pca_model_comparison.csv"),
    index=False
)

print("\n" + "=" * 55)
print("BASELINE VS PCA MODEL COMPARISON")
print("=" * 55)

print(comparison.to_string(index=False))


# --------------------------------------------------
# 12. PCA LOADING HEATMAP
# --------------------------------------------------

encoded_feature_names = preprocessor.get_feature_names_out()

# Group encoded columns back to their original input features.
original_features = X_train.columns.tolist()

grouped_loadings = np.zeros(
    (len(original_features), 3)
)

for i, original_feature in enumerate(original_features):

    matching_indices = []

    for j, encoded_name in enumerate(encoded_feature_names):

        clean_name = encoded_name.split("__", 1)[-1]

        if (
            clean_name == original_feature
            or clean_name.startswith(original_feature + "_")
        ):
            matching_indices.append(j)

    if matching_indices:
        grouped_loadings[i, :] = np.sum(
            pca.components_[:3, matching_indices],
            axis=1
        )


plt.figure(figsize=(12, 8))

plt.imshow(
    grouped_loadings,
    aspect="auto",
    cmap="coolwarm"
)

plt.colorbar(label="Grouped PCA Loading")

plt.xticks(
    range(3),
    ["PC1", "PC2", "PC3"]
)

plt.yticks(
    range(len(original_features)),
    original_features
)

plt.title("PCA Loading Heatmap - Original Features")
plt.xlabel("Principal Components")
plt.ylabel("Original Features")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "steel_pca_loading_heatmap.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# 13. SAVE PCA MODELS AND TRANSFORMATIONS
# --------------------------------------------------

joblib.dump(
    {
        "preprocessor": preprocessor,
        "scaler": scaler,
        "pca": pca,
        "model": rf_3
    },
    os.path.join(MODELS_DIR, "steel_pca_3_model.joblib")
)

joblib.dump(
    {
        "preprocessor": preprocessor,
        "scaler": scaler,
        "pca": pca,
        "model": rf_95
    },
    os.path.join(MODELS_DIR, "steel_pca_95_model.joblib")
)


# --------------------------------------------------
# 14. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 55)
print("PCA ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 55)

print("Original encoded features:", X_train_processed.shape[1])
print("Components for 95% variance:", n_95)

print("\nSaved plots:")
print("- steel_pca_scree_plot.png")
print("- steel_pca_cumulative_variance.png")
print("- steel_pca_loading_heatmap.png")

print("\nSaved comparison:")
print("- steel_pca_model_comparison.csv")

print("\nSaved PCA models:")
print("- steel_pca_3_model.joblib")
print("- steel_pca_95_model.joblib")
