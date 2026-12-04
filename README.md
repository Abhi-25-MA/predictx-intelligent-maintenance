# PredictX – Intelligent Predictive Maintenance
> An Explainable AI Platform for Predicting Equipment Failure

🚀 **Live Demo:** https://predictx-intelligent-maintenance-zcjkwg3dcbmhfn63hvbmqr.streamlit.app

💻 **GitHub Repository:** https://github.com/Abhi-25-MA/predictx-intelligent-maintenance

Predict equipment Remaining Useful Life (RUL), detect abnormal sensor behaviour, and assess equipment risk using the PredictX ML pipeline.

**PredictX** is an end-to-end predictive maintenance platform that uses machine learning and sensor data to estimate equipment **Remaining Useful Life (RUL)**, detect abnormal operating behaviour, assess equipment risk, and provide prediction insights through a REST API and interactive dashboard.

The project combines machine learning, anomaly detection, explainable AI, data monitoring, PostgreSQL persistence, FastAPI, Streamlit, Docker, and automated testing into a production-style architecture.

---

## Problem Statement

Unexpected equipment failures can result in:

- Unplanned downtime
- Increased maintenance costs
- Production disruption
- Equipment damage
- Reactive maintenance decisions

PredictX explores how multivariate sensor data can be used to estimate equipment degradation and provide earlier indications of potential failure.

---

## Key Features

### Remaining Useful Life Prediction

Predicts the estimated number of operating cycles remaining before equipment degradation reaches the defined endpoint.

### Anomaly Detection

Uses **Isolation Forest** to identify sensor observations that differ significantly from expected operating behaviour.

### Risk Assessment

Combines predicted RUL and anomaly information to classify equipment condition as:

- **Healthy**
- **Warning**
- **Critical**

### Explainable AI

Uses **SHAP** to analyse feature contributions and understand which sensor-related features influence model predictions.

### REST API

FastAPI provides endpoints for:

- Health checks
- Model information
- RUL prediction
- Prediction history

### Prediction Persistence

Prediction results are stored in **PostgreSQL**, allowing historical predictions to be retrieved through the API.

### Interactive Dashboard

A Streamlit dashboard provides a user-facing interface for exploring equipment health and prediction results.

### Containerized Deployment

Docker and Docker Compose are used to run:

- FastAPI
- Streamlit
- PostgreSQL

as an integrated application stack.

### Automated Testing

The project includes API and prediction tests and uses **GitHub Actions** for continuous integration.

---

## Dataset

PredictX currently uses the:

**NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset**

Initial development and modelling use the **FD001** subset.

The dataset contains simulated turbofan engine sensor measurements collected over operating cycles while the engines undergo degradation.

> **Disclaimer:** NASA C-MAPSS is a simulated dataset. PredictX is currently a research and portfolio prototype and should not be interpreted as validated performance on real industrial equipment.

---
## System Architecture

![PredictX System Architecture](docs/architecture.png)

---


## Machine Learning Pipeline

```text
NASA C-MAPSS
     │
     ▼
Data Loading & Validation
     │
     ▼
Preprocessing
     │
     ├── Missing-value handling
     └── Feature scaling
     │
     ▼
Feature Engineering
     │
     ├── Original sensor measurements
     ├── Rolling means
     ├── Rolling standard deviations
     └── Sensor differences
     │
     ├───────────────────────┐
     ▼                       ▼
RUL Prediction        Anomaly Detection
Random Forest         Isolation Forest
     │                       │
     └───────────┬───────────┘
                 ▼
          Risk Assessment
                 │
                 ▼
          FastAPI Backend
                 │
        ┌────────┴────────┐
        ▼                 ▼
   PostgreSQL        Streamlit
 Prediction History   Dashboard
```

---

## Model Performance

The final selected RUL model is a **Random Forest Regressor**.

Evaluation was performed on the validation split created from the FD001 training data.

| Metric | Result |
|---|---:|
| MAE | **10.0526** |
| RMSE | **15.1271** |
| R² | **0.8685** |

The Random Forest model was selected as the final RUL prediction model based on the validation results obtained during model comparison.

An MAE of 10.0526 means that the model's predicted RUL differs from the actual RUL by approximately 10.05 operating cycles on average in the validation experiment.

The R² score of 0.8685 indicates that the model explains approximately 86.85% of the variance in the validation target under the current experimental setup.

The RUL target was capped at **125 cycles** during modelling.
---

## Feature Engineering

PredictX generates **88 model features**.

The feature set includes:

- Operating settings
- Original sensor measurements
- 5-cycle rolling mean features
- 5-cycle rolling standard deviation features
- Sensor difference features

The preprocessing pipeline uses:

- Median imputation
- StandardScaler normalization

The preprocessing pipeline is fitted using the training data and reused during prediction.

---

## Anomaly Detection

PredictX uses **Isolation Forest** to identify unusual observations in the engineered feature space.

Current validation monitoring results:

| Metric | Result |
|---|---:|
| Validation records | **4,070** |
| Detected anomalies | **193** |
| Anomaly rate | **4.74%** |
| Monitored features | **88** |
| Drifted features | **32** |
| Drift percentage | **36.36%** |

These monitoring values are based on the current FD001 validation experiment.

---

## Explainable AI

PredictX uses **SHAP (SHapley Additive exPlanations)** to investigate feature contributions to the machine learning predictions.

The explainability component helps answer questions such as:

- Which sensor features influence the prediction?
- Which features contribute toward lower predicted RUL?
- Which features have greater influence on the model?
- How does the model behaviour vary across observations?

SHAP analysis is intended to improve model interpretability rather than treating the model as a black box.

---

## API

PredictX exposes a REST API built with **FastAPI** for equipment health prediction and prediction-history management.

### Example

The `/predict` endpoint accepts sensor data and returns:

- Predicted RUL
- Anomaly flag
- Anomaly score
- Risk level

Prediction results are automatically stored in PostgreSQL and can be retrieved using:

`GET /predictions`

Example response:

```json
{
  "engine_id": 1,
  "cycle": 10,
  "predicted_rul": 124.79,
  "anomaly_flag": 0,
  "risk_level": "Healthy"
}

### Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| GET | `/model-info` | Model and system information |
| POST | `/predict` | Generate equipment predictions |
| GET | `/predictions` | Retrieve prediction history |

### Interactive Documentation

When running locally, interactive Swagger documentation is available at:

```text
http://localhost:8000/docs

---

## Database

Prediction results are persisted in **PostgreSQL**.

The prediction history stores information including:

- Engine ID
- Operating cycle
- Predicted RUL
- Anomaly flag
- Anomaly score
- Risk level
- Prediction timestamp

This allows predictions generated through the API to be retained and queried later.

---

## Dashboard

![PredictX Dashboard](docs/screenshots/dashboard.webp)

PredictX includes a **Streamlit dashboard** for interacting with the predictive maintenance system.

The dashboard is designed to provide visibility into:

- Equipment health
- Predicted RUL
- Risk classification
- Anomaly detection
- Prediction results
- Historical prediction information

When running locally:

```text
http://localhost:8501
```
### API Documentation

![PredictX FastAPI Swagger](docs/screenshots/api-swagger.webp)

### Prediction History

![PredictX PostgreSQL Prediction History](docs/screenshots/prediction-history.png)
---

## Docker Deployment

PredictX can be launched using Docker Compose.

The stack contains:

```text
┌─────────────────────────┐
│      Streamlit          │
│       :8501             │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│       FastAPI           │
│        :8000            │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│      PostgreSQL         │
│        :5432             │
└─────────────────────────┘
```

Start the application with:

```bash
docker compose up --build
```

Stop the application with:

```bash
docker compose down
```

---

## Testing

The project includes automated tests covering:

- API endpoints
- Health checks
- Model information
- Prediction requests
- Request validation
- Prediction history
- Database persistence
- Filtering and limits

Run the test suite with:

```bash
pytest -q
```

The current test suite contains **19 tests**.

---

## Continuous Integration

GitHub Actions is configured to automatically:

1. Check out the repository
2. Set up Python 3.12
3. Install project dependencies
4. Run the automated test suite

Workflow:

```text
Git Push / Pull Request
          │
          ▼
     GitHub Actions
          │
          ▼
   Install Dependencies
          │
          ▼
       Run Tests
          │
          ▼
       CI Result
```

---

## Project Structure

```text
predictx-intelligent-maintenance/
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── dashboard/
│   ├── app.py
│   ├── Dockerfile
│   └── README.md
│
├── database/
│   ├── connection.py
│   └── models.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_models.ipynb
│   └── 04_model_comparison.ipynb
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── explainability/
│
├── simulator/
│
├── monitoring/
│
├── tests/
│   ├── conftest.py
│   └── test_api.py
│
├── artifacts/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .dockerignore
