# Diabetes Prediction Using Logistic Regression

A Machine Learning minor project that predicts diabetes risk (`Outcome`: `0` = No Diabetes, `1` = Diabetes) from eight clinical and demographic health indicators using **Python**, **Scikit-learn**, and **Jupyter Notebook**.

> **Disclaimer:** This project is built strictly for educational and academic purposes. Model predictions are **not** a medical diagnosis.

---

## Project Structure

```text
.
├── dataset/
│   └── diabetes.csv                          # Pima Indians Diabetes Dataset (Kaggle)
├── notebooks/
│   └── diabetes_prediction.ipynb             # Complete executed ML workflow notebook
├── outputs/
│   ├── outcome_distribution.png              # Target class distribution chart
│   ├── invalid_zeros_count.png               # Audit of invalid zero clinical values
│   ├── feature_distributions.png             # Feature distributions by Outcome
│   ├── correlation_heatmap.png               # Feature correlation matrix
│   ├── evaluation_metrics_comparison.png     # Accuracy, Precision, Recall, F1, ROC-AUC
│   ├── confusion_matrix.png                  # Confusion Matrix heatmap
│   ├── roc_curve.png                         # ROC Curve (AUC = 0.8126)
│   └── feature_coefficients.png              # Standardized Logistic Regression coefficients
├── diabetes_prediction_report.pdf            # 2-page academic project report
├── requirements.txt                          # Python dependencies
├── .gitignore                                # Ignored cache/environment files
└── README.md                                 # Project documentation
```

---

## Dataset Description

- **Dataset:** Pima Indians Diabetes Dataset (`dataset/diabetes.csv`, 768 rows × 9 columns, 0 duplicate rows)
- **Target Variable (`Outcome`):**
  - `0` = No Diabetes (`500` records, `65.10%`)
  - `1` = Diabetes (`268` records, `34.90%`)
- **Input Features (8):**
  1. `Pregnancies` — Number of times pregnant
  2. `Glucose` — Plasma glucose concentration (2-hour oral glucose tolerance test)
  3. `BloodPressure` — Diastolic blood pressure (mm Hg)
  4. `SkinThickness` — Triceps skin fold thickness (mm)
  5. `Insulin` — 2-Hour serum insulin (mu U/ml)
  6. `BMI` — Body mass index ($\text{weight in kg} / (\text{height in m})^2$)
  7. `DiabetesPedigreeFunction` — Genetic / family diabetes risk score
  8. `Age` — Age in years

---

## Technologies Used

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn (`SimpleImputer`, `StandardScaler`, `Pipeline`, `LogisticRegression`)
- Jupyter Notebook

---

## Installation & Execution Instructions

### 1. Clone or Download the Repository

```bash
git clone <your-github-repo-url>
cd "<your-repo-folder>"
```

### 2. Create a Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch and Run the Jupyter Notebook

```bash
jupyter notebook notebooks/diabetes_prediction.ipynb
```

Run all cells in order (`Kernel` → `Restart & Run All`) to reproduce the exploratory data analysis, preprocessing, model training, evaluation charts in `outputs/`, and interactive prediction examples.

---

## Methodology & Actual Results

- **Cleaning & Leakage Prevention:** Biologically impossible `0` values in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` are replaced with `NaN`. After a stratified 80/20 split (`614` train / `154` test, `random_state=42`), a `scikit-learn` `Pipeline` fits `SimpleImputer(strategy="median")` and `StandardScaler()` strictly on `X_train`.
- **Model:** `LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)`

### Test Set Performance ($n = 154$)

| Metric | Score |
|---|---:|
| **Accuracy** | `0.7338` (`73.38%`) |
| **Precision** | `0.6032` (`60.32%`) |
| **Recall** | `0.7037` (`70.37%`) |
| **F1-Score** | `0.6496` (`64.96%`) |
| **ROC-AUC** | `0.8126` (`81.26%`) |

- **Confusion Matrix:** `TN = 75`, `FP = 25`, `FN = 16`, `TP = 38` (`113 / 154` correct predictions)
- **Top Positive Predictors:** `Glucose` (`+1.1835`, Odds Ratio `3.2657`) and `BMI` (`+0.7096`, Odds Ratio `2.0332`)
