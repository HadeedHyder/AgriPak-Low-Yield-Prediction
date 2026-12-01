
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.model_selection import StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# 1. Load the same Week 1 training and testing data
# --------------------------------------------------

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")

y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze()
y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# --------------------------------------------------
# 2. Identify numerical and categorical columns
# --------------------------------------------------

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()


# --------------------------------------------------
# 3. Create preprocessing pipelines
# --------------------------------------------------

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


# --------------------------------------------------
# 4. Define five machine learning models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        random_state=42,
        max_iter=10000
    )
}


# --------------------------------------------------
# 5. Configure stratified 5-fold cross-validation
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}


# --------------------------------------------------
# 6. Train and evaluate every model
# --------------------------------------------------

results = []

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print("Evaluating:", model_name)
    print("=" * 55)

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    # Cross-validation on training data only
    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise"
    )

    # Fit on the complete training set
    pipeline.fit(X_train, y_train)

    # Evaluate on the unchanged test set
    y_pred = pipeline.predict(X_test)

    test_accuracy = accuracy_score(y_test, y_pred)
    test_precision = precision_score(y_test, y_pred, zero_division=0)
    test_recall = recall_score(y_test, y_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_pred, zero_division=0)

    result = {
        "Model": model_name,

        "CV Accuracy Mean": cv_scores["test_accuracy"].mean(),
        "CV Accuracy Std": cv_scores["test_accuracy"].std(),

        "CV Precision Mean": cv_scores["test_precision"].mean(),
        "CV Precision Std": cv_scores["test_precision"].std(),

        "CV Recall Mean": cv_scores["test_recall"].mean(),
        "CV Recall Std": cv_scores["test_recall"].std(),

        "CV F1 Mean": cv_scores["test_f1"].mean(),
        "CV F1 Std": cv_scores["test_f1"].std(),

        "Test Accuracy": test_accuracy,
        "Test Precision": test_precision,
        "Test Recall": test_recall,
        "Test F1": test_f1
    }

    results.append(result)

    print(f"CV Accuracy:  {result['CV Accuracy Mean']:.4f} "
          f"+/- {result['CV Accuracy Std']:.4f}")

    print(f"CV Precision: {result['CV Precision Mean']:.4f} "
          f"+/- {result['CV Precision Std']:.4f}")

    print(f"CV Recall:    {result['CV Recall Mean']:.4f} "
          f"+/- {result['CV Recall Std']:.4f}")

    print(f"CV F1:        {result['CV F1 Mean']:.4f} "
          f"+/- {result['CV F1 Std']:.4f}")

    print(f"Test Accuracy:  {test_accuracy:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall:    {test_recall:.4f}")
    print(f"Test F1:        {test_f1:.4f}")


# --------------------------------------------------
# 7. Save the complete comparison table
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = RESULTS_DIR / "model_comparison.csv"

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.round(4).to_string(index=False))

print("\nResults saved to:", results_path)
print("\nAll five models evaluated successfully.")
