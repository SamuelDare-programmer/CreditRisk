# Credit Risk Scoring System

### Final Year Computer Science Project
**University of Benin | Department of Computer Science**

---

## Project Overview

The **Credit Risk Scoring System** is a machine-learning-powered REST API and interactive Streamlit dashboard designed to predict the probability of loan default for digital lending workflows in Nigeria.

Every prediction includes **SHAP (SHapley Additive exPlanations)** feature attributions (top contributing factors plus a rendered waterfall plot) and is persisted to an audit log database for traceability.

## Key Features

- **Leak-Free ML Pipeline:** Benchmarks Logistic Regression, Random Forest, XGBoost, and LightGBM using stratified 5-fold cross-validation with per-fold preprocessing (`SimpleImputer`, fitted `IQRWinsoriser`, `StandardScaler`, `OneHotEncoder`) and SMOTE. Model selection uses cross-validation PR-AUC (`average_precision`) to avoid test-set selection bias.
- **Real-Time Explainability:** Single-pass SHAP computation returns ranked risk factors (`increased_risk` / `decreased_risk`) and a thread-safe base64 PNG waterfall plot.
- **Production-Hardened FastAPI Backend:** API-key auth (`X-API-Key`, constant-time comparison), strict Pydantic v2 date and cross-field validation, threadpool-offloaded CPU inference, lifespan-managed artifact loading, configurable CORS, and generic 500 error masking when `DEBUG=false`.
- **Audit Logging:** Every scoring request logs input payload, predicted probability, risk category, recommendation, full SHAP values, and top-5 risk factors to SQLite (local) or PostgreSQL (Render).
- **Interactive Frontend:** Streamlit dashboard (`streamlit_app.py`) for submitting borrower profiles and inspecting scores, recommendations, and SHAP plots.

## Architecture

```mermaid
graph TD
    A[Streamlit UI / API Consumer] -->|POST /api/v1/score + X-API-Key| B[FastAPI Backend]
    B -->|Constant-time check| C[API Key Auth]
    B -->|Threadpool inference| D[PredictorService]
    D -->|Clean & Engineer| E[DataCleaner + FeatureEngineer]
    E -->|Fitted Pipeline| F[Preprocessor + Model + SHAPExplainer]
    B -->|Audit log| G[(SQLite / PostgreSQL)]
    B -->|Score + SHAP factors + Waterfall PNG| A
```

## Tech Stack

- **Language:** Python 3.11+ (Docker image: `python:3.11-slim`)
- **Machine Learning:** Scikit-learn, LightGBM, XGBoost, Pandas, NumPy, imbalanced-learn (SMOTE), SHAP, Matplotlib
- **API Framework:** FastAPI, Uvicorn, Pydantic v2
- **Frontend:** Streamlit
- **Database:** SQLAlchemy 2.0 (async) with SQLite (`aiosqlite`) locally and PostgreSQL (`asyncpg`) on Render
- **Deployment:** Docker, Docker Compose, Render (`render.yaml`)
- **Testing & Linting:** Pytest, HTTPX, Flake8, Black, isort

## Project Structure

```text
.
├── app/                      # FastAPI application
│   ├── core/                 # Auth, config, exceptions, logging middleware
│   ├── credit_scoring/       # Scoring routes, schemas, PredictorService
│   ├── models/sqlalchemy/    # ScoringLog ORM model
│   └── main.py               # App factory and lifespan handler
├── ml/                       # Machine learning pipeline
│   ├── src/                  # Config, loader, cleaner, engineer, preprocessor, trainer, SHAP, tuner
│   ├── notebooks/            # Exploratory notebooks
│   ├── data/                 # Raw & synthetic datasets (gitignored)
│   └── artefacts/            # Serialized model, preprocessor, and explainer (.pkl)
├── docs/                     # Project knowledge base and decision logs
├── tests/                    # Unit and integration tests
├── streamlit_app.py          # Streamlit dashboard
├── Dockerfile                # Multi-service non-root container image
├── docker-compose.yml        # Local API + Streamlit stack
├── render.yaml               # Render Blueprint (API, frontend, Postgres)
├── start.sh                  # Service router (SERVICE_TYPE=api|frontend)
├── requirements.txt          # Runtime dependencies
└── requirements-dev.txt      # Development, lint, and test dependencies
```

## Local Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/SamuelDare-programmer/CreditRisk.git
cd CreditRisk
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate

pip install -r requirements-dev.txt
cp .env.example .env
```

### 2. Run the API

```bash
uvicorn app.main:app --reload
```

Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### 3. Run the Streamlit UI

```bash
streamlit run streamlit_app.py
```

### 4. Run with Docker Compose

```bash
docker compose up --build
```

- API: `http://localhost:8000`
- Streamlit UI: `http://localhost:8501`

## API Endpoints

- `GET /api/v1/health` — Returns `{"status": "healthy"}` when ML artifacts are loaded, otherwise `{"status": "degraded"}`.
- `POST /api/v1/score` — Requires `X-API-Key` header matching `SECRET_KEY`. Accepts a validated `BorrowerProfile` JSON payload and returns `risk_score`, `risk_category` (`low_risk` < 0.30, `medium_risk` 0.30–<0.50, `high_risk` >= 0.50), `recommendation` (`approve` / `decline`), top-5 `risk_factors`, and optional base64 `shap_waterfall_plot`.

## Model Training

Retrain the pipeline and regenerate `ml/artefacts/*.pkl`:

```bash
python -m ml.src.pipeline --dataset superlender --imbalance smote
```

Available flags:
- `--dataset`: `superlender` (default), `african_credit`, or `synthetic`
- `--imbalance`: `smote` (default), `class_weight`, or `none`
- `--selection-metric`: `average_precision` (default) or `roc_auc`

> **Note:** The deployed model is trained on the SuperLender dataset. Optional Nigerian alternative-data fields on `BorrowerProfile` are validated and stored for schema compatibility and future retraining, and are not weighted by the current model.

### Evaluation Summary (n = 874, 47-Feature Leak-Free Pipeline)

> **Evaluation scope:** Metrics below are from the tuned, leak-free 5-fold CV pipeline evaluated once on the held-out SuperLender test set (`random_state=42`, probability threshold `0.50`). They are academic benchmark results, not evidence of production lending performance.

| Model | AUC-ROC | PR-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (Deployed)** | **0.7259** | **0.4431** | **0.4609** | 0.3926 | **0.5579** |
| LightGBM | 0.7029 | 0.4398 | 0.4144 | 0.4825 | 0.3632 |
| XGBoost | 0.7020 | 0.4387 | 0.4204 | **0.4895** | 0.3684 |
| Random Forest | 0.6593 | 0.3605 | 0.3865 | 0.4632 | 0.3316 |

- Paired DeLong test (Logistic Regression vs. LightGBM): `p = 0.1479` (no statistically significant difference in AUC-ROC; Logistic Regression was selected by 5-fold CV PR-AUC `0.4317`).

## Testing & Linting

```bash
pytest -v
flake8 app ml/src tests streamlit_app.py
```

## Documentation

Project context, phase tracking, architectural decisions, and coding preferences live in [`docs/README.md`](docs/README.md).

## Academic Context

- **Institution:** University of Benin (UNIBEN)
- **Faculty:** Physical Sciences
- **Department:** Computer Science
- **Developer:** Madehin Oluwadamilare Samuel

## License

This project is for academic purposes as part of a final year requirement.
