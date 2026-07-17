# Aegis: Sophisticated Clinical Disease Predictor  

#Live URL : https://somurex.github.io/CodeAlpha_Disease_Prediction/

An advanced client-side & server-integrated Machine Learning pipeline and visual telemetry dashboard. Aegis models clinical datasets (Heart Disease, Diabetes, and Breast Cancer) from the UCI Machine Learning Repository to evaluate patient risk factors across multiple classification architectures in real time.

## 🚀 Key Features

*   **Multi-Model Engine**: Seamlessly switch between classification models:
    *   **Heart Disease (UCI Cleveland)**: Evaluates risk based on 13 attributes including resting ECG, cholesterol, age, and chest pain indicators.
    *   **Diabetes (UCI Pima Indians)**: Assesses probabilities using BMI, glucose concentration, insulin metrics, and genetic pedigree profiles.
    *   **Breast Cancer (UCI Wisconsin)**: Classifies tissue biopsies using digitized cell nuclei attributes (mean radius, texture, perimeter, area, smoothness, and concavity).
*   **Multi-Algorithm Interface**: Supports direct comparative analysis across four ML architectures:
    *   **Support Vector Machines (SVM)**: Firm margin decision borders.
    *   **Logistic Regression**: Standard probability sigmoid scaling.
    *   **Random Forests**: Quantized ensemble tree majority votes.
    *   **Gradient Boosting (XGBoost)**: Calibrated residuals booster predictions.
*   **Dual Execution Modes**:
    *   *Live ML Mode*: Runs real-time Python model inference served via a Flask REST API.
    *   *Simulation Mode*: Automatic client-side mathematical fallback if the Flask server is offline.
*   **Premium Glassmorphic Dashboard**: Fully responsive dark-mode productivity workspace centering on depth-focused layouts, subtle analogue grain filters, circular risk indicators, dynamic JSON payload viewers, and live feature-importance telemetry charts.

---

## 🛠️ Repository Architecture

*   `train.py`: Preprocesses raw UCI clinical data, trains models, extracts permutation importances, and exports validation telemetry metrics.
*   `app.py`: Lightweight Flask server serving `/predict` (inference) and `/metrics` (telemetry) API endpoints.
*   `index.html`: Main dashboard template structured with custom SVG medical illustrations.
*   `style.css`: Core design system using Inter typography, grain overlays, 3D rotated window states, and cubic-bezier entry transitions.
*   `app.js`: Connects front-end inputs to Flask inference requests, renders visual stats, and handles fallback math.
*   `models/`: Directory housing trained standardizers (`scaler_*.joblib`), model binaries (`model_*.joblib`), and evaluation stats (`metrics.json`).

---

## 💻 Quick Start Guide

### 1. Pre-requisites & Setup
Ensure you have Python 3.8+ installed. Initialize a virtual environment and install the required machine learning packages:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Data Collection & Model Training
Execute the training script. This will automatically download raw datasets from the UCI databases, clean missing entries, normalize scales, train the models, and compile metric benchmarks:
```bash
python train.py
```

### 3. Launch Backend API Server
Start the Flask model serving endpoint on port 5000:
```bash
python app.py
```

### 4. Open the Web Dashboard
Serve the front-end page locally on port 8000 using Python's built-in server (or double-click `index.html` directly):
```bash
python -m http.server 8000
```
Open [http://localhost:8000](http://localhost:8000) in your browser. The connection badge will read `LIVE ML ACTIVE` when linked to the running Flask server!

---

## 📊 Evaluation Metrics Summary

Validation benchmarks evaluated on holdout datasets (trained in `train.py`):

| Dataset / Model | Classifier | Test Accuracy | Validation AUC |
|---|---|---|---|
| **Heart Disease** | SVM | 85.25% | 0.9232 |
| | Logistic Regression | 88.52% | 0.9405 |
| | Random Forest | 85.25% | 0.9367 |
| | XGBoost | 78.69% | 0.9026 |
| **Diabetes** | SVM | 73.38% | 0.8007 |
| | Logistic Regression | 70.13% | 0.8124 |
| | Random Forest | 76.62% | 0.8189 |
| | XGBoost | 77.27% | 0.8172 |
| **Breast Cancer** | SVM | 94.74% | 0.9878 |
| | Logistic Regression | 92.11% | 0.9821 |
| | Random Forest | 94.74% | 0.9841 |
| | XGBoost | 92.11% | 0.9775 |

---

## 📜 License
This project is built as part of the CodeAlpha ML Internship Program. UCI Clinical Datasets are subject to their respective licensing agreements.
