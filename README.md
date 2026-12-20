# Credit Risk Analysis with Ensemble Methods

An end-to-end supervised machine learning project for predicting whether a loan applicant is likely to default. The analysis uses exploratory data analysis (EDA), targeted data cleaning and preprocessing, several baseline classifiers, randomized hyperparameter search, and ensemble voting to compare approaches for credit-risk classification.

The accompanying Jupyter notebook walks through the complete workflow and evaluates the models on an imbalanced binary classification problem:

- **Target:** `loan_status`
- **Class 0:** Loan did not default
- **Class 1:** Loan defaulted
- **Problem type:** Binary classification
- **Primary optimization metric:** Recall for the defaulted-loan class, because missed defaults (false negatives) are more costly in this setting

## Why Recall Matters

The dataset is approximately 78% non-default (`0`) and 22% default (`1`). Accuracy alone can therefore be misleading: a model can perform well overall while failing to identify many risky applicants.

This project prioritizes **recall for class 1**, supported by precision-recall curves, F1 scores, confusion matrices, and train/test accuracy comparisons to detect overfitting and balance model performance.

## Project Workflow

### 1. Exploratory Data Analysis

The dataset contains 12 columns and 11 potential predictor features. The notebook explores:

- Target-class balance
- Feature distributions and relationships with `loan_status`
- Numeric and categorical feature behavior
- Missing values
- Duplicate records
- Correlations and outliers

The EDA also identifies a qualitative profile of higher-risk applicants, including lower income, renting status, lower loan grades, higher interest rates and loan-to-income ratios, and previous defaults.

### 2. Data Cleaning

The notebook applies several cleanup steps:

- Removes duplicate rows
- Drops rows with invalid extreme ages
- Removes implausible extreme employment lengths
- Handles missing values for employment length and interest rate
- Removes the highly correlated `cb_person_cred_hist_length` feature

Before training, the cleaned data is separated into numeric, nominal categorical, and ordinal categorical features.

### 3. Preprocessing

The preprocessing pipeline uses `ColumnTransformer` with:

- **Simpler imputer + RobustScaler** for numeric features
- **OneHotEncoder** for nominal categorical features
- **OrdinalEncoder + MinMaxScaler** for ordinal categorical features

The project uses a stratified train/test split so the minority default class retains a similar proportion in both subsets. The transformation pipeline is fitted only on training data and is then reused to transform test data, preventing data leakage.

## Models Evaluated

The notebook compares decision-tree and linear baselines with several ensemble approaches:

| Model | Type |
| --- | --- |
| Decision Tree | Baseline tree |
| Logistic Regression | Baseline linear model |
| KNN Classifier | Baseline distance-based model |
| Random Forest | Bagging ensemble |
| XGBoost | Gradient boosting ensemble |
| CatBoost | Gradient boosting ensemble |
| Tuned Random Forest | Hyperparameter-optimized ensemble |
| Tuned XGBoost | Hyperparameter-optimized ensemble |
| Tuned CatBoost | Hyperparameter-optimized ensemble |
| Hard Voting Classifier | Ensemble voting |
| Soft Voting Classifier | Probability-weighted ensemble voting |

Random Forest, XGBoost, and CatBoost receive randomized hyperparameter tuning with cross-validation, using recall for the default class as the search score.

## Reported Results

The notebook reports the following findings:

- CatBoost has the strongest initial weighted F1 score at approximately **93.5%**.
- Random Forest has the strongest initial recall for the default class at approximately **76%**.
- After tuning, **XGBoost** provides the strongest precision-recall curve.
- The tuned XGBoost model achieves approximately **82.5% recall** for class 1 and a weighted F1 score of approximately **88%**.
- The soft-voting classifier is slightly more balanced, with higher weighted F1 but slightly lower recall than tuned XGBoost.

These values are exploratory notebook results and may vary with preprocessing, package versions, or search randomness.

## Feature Importance

The tuned XGBoost model identifies the following feature categories as especially important:

- `person_home_ownership`
- `loan_intent`
- `loan_percent_income`

`person_age` and `person_emp_length` have comparatively low importance in the final XGBoost analysis.

## Dataset

The notebook currently expects a CSV file named:

```text
credit risk analysis dataset.csv
```

Place that file in the repository root before running the notebook. The dataset should contain the columns described below.

| Feature | Description |
| --- | --- |
| `person_age` | Applicant age |
| `person_income` | Annual income |
| `person_home_ownership` | Home ownership status |
| `person_emp_length` | Employment length in years |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Loan grade |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate |
| `loan_status` | Target: `0` for non-default, `1` for default |
| `loan_percent_income` | Loan amount as a percentage of income |
| `cb_person_default_on_file` | Historical default indicator |
| `cb_person_cred_hist_length` | Credit history length |

The CSV is not included in this repository. Use the notebook's dataset table and this README as a schema reference if supplying a local copy.

## Getting Started

### Run in Google Colab

The notebook contains an Open in Colab button near the top. Before running it:

1. Upload `credit risk analysis dataset.csv` to the Colab working directory.
2. Run the CatBoost installation cell.
3. Run the notebook from top to bottom.

### Run Locally

1. Create and activate a Python environment.
2. Install the required packages:

```bash
pip install jupyter pandas numpy matplotlib seaborn scikit-learn catboost xgboost joblib
```

3. Copy the dataset CSV into the repository root.
4. Start Jupyter:

```bash
jupyter notebook
```

5. Open `credit_risk_analysis_using_ensemble_methods.ipynb` and run all cells.

The notebook's hyperparameter searches can take substantial time, particularly with XGBoost and CatBoost, and runtime will vary with the hardware and dataset size.

## Generated Output

The notebook saves the final preprocessing and model pipeline with `joblib`:

```text
final_project_pipeline.joblib
```

The serialized pipeline is designed to accept new loan-applicant features and apply the same preprocessing and XGBoost model configuration used during training.

## Repository Structure

```text
.
├── credit_risk_analysis_using_ensemble_methods.ipynb
└── README.md
```

## Possible Extensions

- Compare oversampling, undersampling, and SMOTE with `imbalanced-learn`
- Tune a larger hyperparameter search space
- Try Bayesian optimization
- Evaluate LightGBM and additional ensemble methods
- Remove low-importance features and measure the effect
- Add cost-sensitive learning or sample weights to minimize financial loss
- Add calibration and a reviewable decision threshold for real-world deployment

## Limitations

This project is a data science experiment rather than a production lending system. Credit decisions can have significant legal and financial consequences, so a deployed solution would require representative data, external validation, fair-lending review, monitoring, calibration, explainability, and an accountable human-review process.
