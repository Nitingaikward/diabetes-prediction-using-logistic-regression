"""End-to-end ML workflow runner for Diabetes Prediction Using Logistic Regression."""

from pathlib import Path
import subprocess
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

IGNORED_DIRS = {".git", "__pycache__", ".ipynb_checkpoints", ".venv", "venv", "env"}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def _collect_project_files(root: Path) -> list[Path]:
    """Return sorted project files excluding cache, venv, and .git directories."""
    files = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = set(path.relative_to(root).parts[:-1])
        if rel_parts & IGNORED_DIRS or path.suffix in IGNORED_SUFFIXES:
            continue
        files.append(path)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix().lower())


def inspect_repository_files(root: Path) -> None:
    """List all project files and highlight files added locally but not yet in the Git repo."""
    all_files = _collect_project_files(root)
    git_dir = root / ".git"

    if not git_dir.exists():
        print("Git Repository Status: NOT INITIALIZED (0 files committed to a Git repo yet).")
        print(f"All Local Project Files ({len(all_files)} files — all pending upload/commit):")
        for path in all_files:
            rel = path.relative_to(root).as_posix()
            print(f"  [NOT IN REPO] {rel} ({path.stat().st_size} bytes)")
        return

    tracked_out = subprocess.check_output(
        ["git", "-C", str(root), "ls-files"], text=True, encoding="utf-8"
    )
    tracked = set(tracked_out.splitlines())

    status_out = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"], text=True, encoding="utf-8"
    )
    added_or_untracked: set[str] = set()
    modified: set[str] = set()
    for line in status_out.splitlines():
        if len(line) < 4:
            continue
        code, rel_path = line[:2], line[3:].strip().strip('"')
        if "?" in code or "A" in code:
            added_or_untracked.add(rel_path)
        elif "M" in code:
            modified.add(rel_path)

    print(f"All Project Files ({len(all_files)} total):")
    for path in all_files:
        rel = path.relative_to(root).as_posix()
        if rel in added_or_untracked:
            tag = "[ADDED / NOT IN REPO]"
        elif rel in modified:
            tag = "[MODIFIED / UNCOMMITTED]"
        elif rel in tracked:
            tag = "[IN REPO]"
        else:
            tag = "[NOT IN REPO]"
        print(f"  {tag:24s} {rel} ({path.stat().st_size} bytes)")

    not_in_repo = [
        p.relative_to(root).as_posix()
        for p in all_files
        if p.relative_to(root).as_posix() not in tracked or p.relative_to(root).as_posix() in added_or_untracked
    ]
    print(f"\nFiles added / not yet committed to repo ({len(not_in_repo)}):")
    for rel in not_in_repo:
        print(f"  + {rel}")


def run_workflow() -> None:
    """Execute the full ML workflow in order and print all project files below."""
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

    print("\n=== STEP 8: ALL PROJECT FILES & REPOSITORY STATUS ===")
    inspect_repository_files(PROJECT_ROOT)


if __name__ == "__main__":
    run_workflow()
