
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. PROJECT PATHS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "steel_industry")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# 2. LOAD DATA

X_train = pd.read_csv(os.path.join(DATA_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(DATA_DIR, "X_test.csv"))

y_train = pd.read_csv(os.path.join(DATA_DIR, "y_train.csv")).squeeze()
y_test = pd.read_csv(os.path.join(DATA_DIR, "y_test.csv")).squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# 3. IDENTIFY FEATURES

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical features:", numeric_features)
print("\nCategorical features:", categorical_features)


# 4. PREPROCESSING

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# 5. DEFINE MODELS

models = {
    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# 6. FIVE-FOLD CROSS VALIDATION

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []
trained_models = {}

print("\nSTARTING MODEL COMPARISON...\n")

for model_name, model in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    cv_rmse = -cv_scores

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": model_name,
        "Test MAE": mae,
        "Test RMSE": rmse,
        "Test R2": r2,
        "CV Mean RMSE": cv_rmse.mean(),
        "CV Std RMSE": cv_rmse.std()
    })

    trained_models[model_name] = pipeline

    print("=" * 45)
    print("MODEL:", model_name)
    print("Test MAE:", round(mae, 4))
    print("Test RMSE:", round(rmse, 4))
    print("Test R2:", round(r2, 4))
    print("CV Mean RMSE:", round(cv_rmse.mean(), 4))
    print("CV Std RMSE:", round(cv_rmse.std(), 4))


# 7. SAVE RESULTS

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="CV Mean RMSE",
    ascending=True
)

results_path = os.path.join(
    RESULTS_DIR,
    "steel_model_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\nFINAL MODEL COMPARISON:")
print(results_df.to_string(index=False))


# 8. SELECT BEST MODEL

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

model_path = os.path.join(
    MODELS_DIR,
    "steel_baseline_model.joblib"
)

joblib.dump(best_model, model_path)

print("\n" + "=" * 45)
print("BEST MODEL:", best_model_name)
print("Saved model:", model_path)
print("Saved results:", results_path)
print("=" * 45)
 