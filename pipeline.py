"""Core preprocessing, training, evaluation, and prediction pipeline."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_ORDER = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

INVALID_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# Validation bounds: (min_value, max_value, must_be_whole_number)
FEATURE_RULES = {
    "Pregnancies": (0, 25, True),
    "Glucose": (1, 500, False),
    "BloodPressure": (1, 250, False),
    "SkinThickness": (1, 150, False),
    "Insulin": (1, 1200, False),
    "BMI": (5.0, 100.0, False),
    "DiabetesPedigreeFunction": (0.01, 5.0, False),
    "Age": (1, 120, True),
}


def load_and_clean_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load diabetes.csv read-only and mark invalid clinical zeros as NaN."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    expected_cols = set(FEATURE_ORDER + ["Outcome"])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    df_clean = df.copy()
    df_clean[INVALID_ZERO_COLS] = df_clean[INVALID_ZERO_COLS].replace(0, np.nan)
    return df_clean


def split_dataset(
    df_clean: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Separate features/target and perform a stratified train-test split."""
    X = df_clean[FEATURE_ORDER]
    y = df_clean["Outcome"]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def build_logistic_pipeline(random_state: int = 42) -> Pipeline:
    """Create a leak-free Pipeline: median imputer -> scaler -> LogisticRegression."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=random_state,
                    max_iter=1000,
                ),
            ),
        ]
    )


def evaluate_pipeline(
    trained_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute test predictions, classification metrics, and confusion matrix."""
    y_pred = trained_pipeline.predict(X_test)
    y_prob = trained_pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    return {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": cm,
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=["No Diabetes (0)", "Diabetes (1)"],
            digits=4,
        ),
    }


def get_feature_coefficients(trained_pipeline: Pipeline) -> pd.DataFrame:
    """Return sorted Logistic Regression coefficients and odds ratios."""
    classifier = trained_pipeline.named_steps["classifier"]
    return (
        pd.DataFrame(
            {
                "Feature": FEATURE_ORDER,
                "Coefficient": classifier.coef_[0],
                "Odds_Ratio": np.exp(classifier.coef_[0]),
            }
        )
        .sort_values(by="Coefficient", ascending=False)
        .reset_index(drop=True)
    )


def validate_patient_inputs(patient_data: dict[str, Any]) -> pd.DataFrame:
    """Validate all 8 inputs and return a single-row DataFrame in FEATURE_ORDER."""
    validated: dict[str, int | float] = {}
    for feature in FEATURE_ORDER:
        if feature not in patient_data:
            raise ValueError(f"Missing required feature: '{feature}'")

        raw_val = patient_data[feature]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float, np.number)):
            raise ValueError(f"'{feature}' must be numeric, got {type(raw_val).__name__}.")

        val = float(raw_val)
        if not np.isfinite(val):
            raise ValueError(f"'{feature}' must be a finite number (not NaN or Inf).")

        min_val, max_val, must_be_int = FEATURE_RULES[feature]
        if must_be_int and not val.is_integer():
            raise ValueError(f"'{feature}' must be a whole number, got {raw_val}.")

        if val < min_val or val > max_val:
            raise ValueError(
                f"'{feature}' value {raw_val} is out of valid range [{min_val}, {max_val}]."
            )

        validated[feature] = int(val) if must_be_int else val

    return pd.DataFrame([[validated[col] for col in FEATURE_ORDER]], columns=FEATURE_ORDER)


def predict_diabetes(
    trained_pipeline: Pipeline,
    Pregnancies: int,
    Glucose: float,
    BloodPressure: float,
    SkinThickness: float,
    Insulin: float,
    BMI: float,
    DiabetesPedigreeFunction: float,
    Age: int,
) -> dict[str, Any]:
    """Predict diabetes risk using an already trained scikit-learn Pipeline."""
    patient_dict = {
        "Pregnancies": Pregnancies,
        "Glucose": Glucose,
        "BloodPressure": BloodPressure,
        "SkinThickness": SkinThickness,
        "Insulin": Insulin,
        "BMI": BMI,
        "DiabetesPedigreeFunction": DiabetesPedigreeFunction,
        "Age": Age,
    }
    input_df = validate_patient_inputs(patient_dict)

    prediction = int(trained_pipeline.predict(input_df)[0])
    label = "Diabetes predicted" if prediction == 1 else "No Diabetes predicted"

    prob_diabetes = None
    prob_no_diabetes = None
    if hasattr(trained_pipeline, "predict_proba"):
        probs = trained_pipeline.predict_proba(input_df)[0]
        prob_no_diabetes = float(probs[0])
        prob_diabetes = float(probs[1])

    return {
        "prediction": prediction,
        "label": label,
        "probability_diabetes": prob_diabetes,
        "probability_no_diabetes": prob_no_diabetes,
    }
