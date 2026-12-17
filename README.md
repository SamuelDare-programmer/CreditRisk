# Credit Risk Scoring System

An end-to-end credit-risk classification project using the SuperLender dataset. The repository combines a machine-learning workflow, model evaluation and SHAP explanations, a FastAPI scoring service, and a Streamlit frontend.

> **Evaluation scope:** Metrics below are from a tuned-model evaluation on a held-out test set. They are not evidence of production lending performance. The API also has two known validation defects, listed under Known Limitations.

## Project Overview

- **Task:** Binary classification of loan default.
- **Dataset:** 4,368 SuperLender records joined from performance, demographic, and previous-loan files.
- **Split:** Stratified 80/20 train/test split with random_state=42.
- **Deployed model artifact:** Tuned LightGBM classifier.
- **Model input:** 45 transformed features from the SuperLender dataset.
- **Serving:** FastAPI backend, API-key authentication, Streamlit frontend.
- **Deployment configuration:** Docker, Docker Compose, and Render.

## Workflow

1. Load and join the SuperLender performance, demographic, and previous-loan datasets.
2. Clean the merged data, handle missing values and outliers, and engineer repayment-related features.
3. Train and evaluate baseline and tuned classifiers.
4. Apply SMOTE only to training data, including within cross-validation folds. The held-out test set is not resampled.
5. Explain predictions from the deployed LightGBM model with SHAP.
6. Serve borrower risk scores through FastAPI and the Streamlit application.

## Dataset and Evaluation Protocol

The project uses three files: trainperf.csv, traindemographics.csv, and trainprevloans.csv.

| Partition | Records | Defaults | Default rate |
|---|---:|---:|---:|
| Full dataset | 4,368 | 952 | 21.79% |
| Training set | 3,494 | 762 | 21.81% |
| Training set after SMOTE | 5,464 | 2,732 | 50.00% |
| Held-out test set | 874 | 190 | 21.74% |

The split is stratified. SMOTE is applied to the training partition and within training folds during cross-validation; the held-out test set retains its original class distribution.

### Data preparation

The pipeline includes:

- Joining the three SuperLender data sources.
- Dropping identifiers and three highly sparse columns: bank_branch_clients, level_of_education_clients, and referredby.
- Imputing missing numerical and categorical values.
- Parsing dates and deriving features such as age and loan/account timing.
- IQR-based outlier treatment (winsorisation).
- Scaling numerical features and one-hot encoding categorical features.
- Persisting the fitted preprocessing pipeline for inference.

Some source columns have substantial missingness: bank_branch_clients (99.24%), level_of_education_clients (89.86%), and referredby (86.56%). These are excluded rather than presented as reliable model inputs.

## Model Development and Results

Four classifiers were benchmarked: Logistic Regression, Random Forest, XGBoost, and LightGBM.

GridSearchCV tuning was performed for Logistic Regression, XGBoost, and LightGBM using five-fold StratifiedKFold cross-validation and ROC-AUC scoring. Random Forest was benchmarked but was **not hyperparameter-tuned**. SMOTE was applied inside training folds to avoid resampling validation data.

### Tuned-model performance

Held-out test metrics (n = 874), evaluated at a probability threshold of 0.50:

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | **0.7211** | 0.4383 | 0.3755 | **0.5474** | **0.4454** |
| Random Forest | 0.6539 | 0.3604 | 0.4380 | 0.3158 | 0.3670 |
| XGBoost | 0.6907 | 0.4276 | 0.4926 | 0.3526 | 0.4110 |
| LightGBM | 0.6992 | **0.4448** | **0.5115** | 0.3526 | 0.4174 |

**Interpretation**

- Logistic Regression achieved the highest ROC-AUC and recall in this evaluation.
- LightGBM achieved the highest PR-AUC, precision, and F1 among the reported tuned-model results.
- The results show a precision–recall trade-off; no model leads on every metric.
- The majority-class accuracy on the test set is 78.26%, compared with 78.60% for LightGBM. Accuracy alone therefore provides little evidence of useful default detection.
- The PR-AUC baseline is approximately the positive-class prevalence (21.74%); all four models exceed that baseline.

### Statistical comparison: Logistic Regression vs. LightGBM

The observed ROC-AUC favoured Logistic Regression (0.7211 vs. 0.6992), but the statistical tests did not establish a significant difference:

- DeLong test: p = 0.2011.
- Paired bootstrap with 2,000 resamples: p = 0.2030.
- The 95% confidence interval for the paired ROC-AUC difference includes zero.

The deployed serialized model is tuned LightGBM. The audit compared its predictions with a freshly fitted tuned LightGBM model and found a maximum absolute probability difference of 0.0. The evaluation still shows that LightGBM did not lead on ROC-AUC or recall; the statistical comparison did not establish a significant ROC-AUC difference.

## Explainability and Preliminary Group Analysis

The deployed LightGBM model is paired with SHAP TreeExplainer for feature-level explanations. The API returns the top risk factors for an individual prediction. In the current persistence implementation, the shap_values field stores the same top-five factor list as top_factors, not the complete vector of all 45 SHAP values.

A preliminary group-disparity analysis was performed on the held-out test set using features actually present in the deployed model:

- Age group
- Bank account type
- Employment status

The analysis compares group-level SHAP contributions, default rates, and decline rates. It is exploratory, not a comprehensive fairness or regulatory audit. Some categories have very small sample sizes, making their observed rates unstable.

### Alternative-data clarification

The repository also contains a synthetic Nigerian alternative-credit-data generator and optional API schema fields such as BVN availability, betting-account activity, and telco provider. These fields are **not present in the SuperLender training dataset and are not among the deployed model's 45 input features**. The synthetic data is separate from the deployed training/evaluation workflow, and the optional API fields are dropped by the fitted preprocessing transformer. This README does not attribute predictive value or fairness findings to those fields.

## API and Application

The backend uses FastAPI and shared API-key authentication through the X-API-Key header. The key is checked against the configured application secret. This is not JWT authentication and there is no per-lender identity system in the current implementation.

| Method | Route | Purpose |
|---|---|---|
| POST | /api/v1/score | Score a borrower profile |
| GET | /api/v1/health | Check model/service health |

The API is mounted under /api/v1. Interactive documentation is available at /docs when the service is running.

Current risk-category mapping:

| Risk score | Category | Recommendation |
|---|---|---|
| s < 0.30 | low_risk | approve |
| 0.30 ≤ s < 0.50 | medium_risk | approve |
| s ≥ 0.50 | high_risk | decline |

Scoring records are persisted in the scoring_logs table. The current schema does not include a lenders table, lender_id foreign key, or persisted latency column.

## Known Limitations and Outstanding Fixes

A repository and runtime audit identified the following issues. They are disclosed here rather than describing the API as fully validated or production-ready.

1. **Birthdate validation (TC-13):** A malformed date string such as 15-04-1990 is currently accepted and the API returns HTTP 200. The request schema uses a plain string without strict date-format validation. Add explicit validation and a regression test.
2. **Omitted optional fields (TC-17):** Omitting all six optional alternative-data fields can cause HTTP 500. Missing annual-income data is converted to a string sentinel before feature engineering attempts a numeric division. Make this path robust to absent optional fields and add a regression test.
3. **Feature dtype handling:** On Windows, engineered integer flags can be int32, while feature-type detection currently checks only int64 and float64. This can silently exclude is_repeat_customer and loan_escalation_flag from the transformed feature set. Also, is_repeat_customer is constant in the source data (all 4,368 rows have loannumber values from 2 to 27), so it has no variation to learn from.
4. **Alternative-data claims:** Synthetic alternative-data fields are not inputs to the deployed model. They should not be described as deployed predictive features until training data, preprocessing, model evaluation, and fairness analysis are updated to include them.
5. **Fairness scope:** The available group analysis is exploratory and based on actual model features. It does not establish that the model is fair or compliant with lending regulations.

## Technology Stack

- **Language:** Python
- **Data and ML:** Pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), XGBoost, LightGBM
- **Explainability:** SHAP
- **API:** FastAPI, Pydantic
- **Database and migrations:** PostgreSQL, SQLAlchemy, Alembic
- **Frontend:** Streamlit
- **Infrastructure:** Docker, Docker Compose, Render

## Repository Layout

The repository separates the API application, machine-learning pipeline, model artefacts, and tests. Key areas include:

- app/ — FastAPI application, request schemas, scoring services, and persistence.
- ml/ — dataset loading, cleaning, feature engineering, preprocessing, training, tuning, and explainability.
- ml/artefacts/ — serialized model, preprocessor, and explainer used by inference.
- tests/ — API and application tests.
- Dockerfile, docker-compose.yml, and render.yaml — container and deployment configuration.

## Run Locally

1. Clone the repository:

   git clone https://github.com/SamuelDare-programmer/CreditRisk.git
   cd CreditRisk

2. Create and activate a virtual environment:

   python -m venv .venv
   source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1

3. Install dependencies:

   pip install -r requirements.txt

4. Configure the environment variables expected by the application, including the API secret and database connection string. For local containerized development, review docker-compose.yml; for Render, review render.yaml. Do not commit real secrets.

5. Start the API:

   uvicorn app.main:app --reload

The API is served at http://localhost:8000 and interactive documentation is at http://localhost:8000/docs. Scoring and health routes are under /api/v1.

For containerized development, review the provided Docker Compose configuration. The Render deployment uses the repository's Docker image; ML artefacts are copied into that image by the Docker build rather than mounted from a Render disk.

## Reproducibility and Evidence

- Evaluation uses a fixed stratified split with random_state=42.
- Cross-validation uses five stratified folds with shuffling and random_state=42.
- SMOTE is applied within training folds during tuning and to the training partition, never to the held-out test set.
- The deployed LightGBM artifact matches a fresh tuned-model fit in the audit's probability comparison.
- Rerun the pipeline when code, data, dependencies, or random seeds change.

## Academic Context

This project was developed as a final-year Computer Science project at the University of Benin. It is an applied academic project and should not be interpreted as a live credit decisioning service validated for real-world lending deployment.

## License

No open-source license is specified in this repository. Unless a license is added, standard copyright restrictions apply.
