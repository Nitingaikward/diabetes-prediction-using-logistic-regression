"""End-to-end ML workflow runner for Diabetes Prediction Using Logistic Regression."""

from pathlib import Path
import joblib

from src.pipeline import (
    build_logistic_pipeline,
    evaluate_pipeline,
    get_feature_coefficients,
    load_and_clean_dataset,
    predict_diabetes,
    split_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "dataset" / "diabetes.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_PATH = OUTPUT_DIR / "diabetes_model_pipeline.joblib"


def run_workflow() -> None:
    """Execute the full ML workflow: load, clean, split, train, evaluate, save, predict."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== STEP 1: LOAD & CLEAN DATASET ===")
    df_clean = load_and_clean_dataset(DATA_PATH)
    print(f"Dataset shape: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns")
    print("Invalid zeros converted to NaN:")
    print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])

    print("\n=== STEP 2: STRATIFIED TRAIN-TEST SPLIT ===")
    X_train, X_test, y_train, y_test = split_dataset(df_clean, test_size=0.2, random_state=42)
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

    print("\n=== STEP 3: BUILD & TRAIN PIPELINE ===")
    model_pipeline = build_logistic_pipeline(random_state=42)
    model_pipeline.fit(X_train, y_train)
    print("Trained Pipeline: SimpleImputer(median) -> StandardScaler -> LogisticRegression(balanced)")

    print("\n=== STEP 4: MODEL EVALUATION ===")
    results = evaluate_pipeline(model_pipeline, X_test, y_test)
    print(f"Accuracy  : {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)")
    print(f"Precision : {results['precision']:.4f} ({results['precision'] * 100:.2f}%)")
    print(f"Recall    : {results['recall']:.4f} ({results['recall'] * 100:.2f}%)")
    print(f"F1-Score  : {results['f1_score']:.4f} ({results['f1_score'] * 100:.2f}%)")
    print(f"ROC-AUC   : {results['roc_auc']:.4f} ({results['roc_auc'] * 100:.2f}%)")
    tn, fp, fn, tp = results["confusion_matrix"].ravel()
    print(f"Confusion Matrix -> TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("\nClassification Report:")
    print(results["classification_report"])

    print("=== STEP 5: FEATURE COEFFICIENTS ===")
    coef_df = get_feature_coefficients(model_pipeline)
    print(coef_df.round(4).to_string(index=False))

    print("\n=== STEP 6: SAVE TRAINED PIPELINE ===")
    joblib.dump(model_pipeline, MODEL_PATH)
    print(f"Saved model pipeline to: {MODEL_PATH}")

    print("\n=== STEP 7: SAMPLE PREDICTION DEMO (EDUCATIONAL ONLY) ===")
    sample = predict_diabetes(
        model_pipeline,
        Pregnancies=4,
        Glucose=155,
        BloodPressure=78,
        SkinThickness=32,
        Insulin=150,
        BMI=34.5,
        DiabetesPedigreeFunction=0.68,
        Age=45,
    )
    print(
        f"Sample Prediction -> Class {sample['prediction']} ({sample['label']}), "
        f"Diabetes Probability = {sample['probability_diabetes']:.4f} "
        "[Educational prediction only - NOT a medical diagnosis]"
    )


if __name__ == "__main__":
    run_workflow()
