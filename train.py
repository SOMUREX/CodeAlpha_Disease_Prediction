import os
import json
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
import joblib

# Create models directory
os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Datasets download configurations
DATASETS = {
    "heart": {
        "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        "filepath": "data/heart_disease.csv",
        "columns": [
            "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
            "exang", "oldpeak", "slope", "ca", "thal", "target"
        ]
    },
    "diabetes": {
        "url": "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
        "filepath": "data/diabetes.csv",
        "columns": [
            "pregnancies", "glucose", "bp", "skin_thickness", "insulin", "bmi",
            "pedigree", "age", "target"
        ]
    }
}

def download_data():
    print("--- Starting Dataset Telemetry Collection ---")
    for name, config in DATASETS.items():
        if not os.path.exists(config["filepath"]):
            print(f"Downloading {name} dataset from {config['url']}...")
            try:
                urllib.request.urlretrieve(config["url"], config["filepath"])
                print(f"Successfully saved {name} dataset to {config['filepath']}")
            except Exception as e:
                print(f"Error downloading {name}: {e}")
        else:
            print(f"Dataset {name} already present locally.")

def load_clean_heart():
    # Heart Disease (Cleveland) cleaning
    df = pd.read_csv(DATASETS["heart"]["filepath"], names=DATASETS["heart"]["columns"])
    # Handle missing values '?'
    df = df.replace('?', np.nan)
    # Fill missing values and cast to float
    df['ca'] = pd.to_numeric(df['ca']).fillna(df['ca'].astype(float).median())
    df['thal'] = pd.to_numeric(df['thal']).fillna(df['thal'].astype(float).median())
    
    # Binary classification target mapping (0 = healthy, >0 = disease risk)
    df['target'] = (df['target'] > 0).astype(int)
    
    # Use features that match the front-end configuration
    # front-end: age, trestbps, chol, thalach, oldpeak, cp, exang
    features = ["age", "trestbps", "chol", "thalach", "oldpeak", "cp", "exang"]
    X = df[features].astype(float)
    y = df["target"].astype(int)
    return X, y

def load_clean_diabetes():
    # Diabetes cleaning
    df = pd.read_csv(DATASETS["diabetes"]["filepath"], names=DATASETS["diabetes"]["columns"])
    
    # Zero values are markers for missing values in physiological metrics
    zero_cols = ["glucose", "bp", "bmi"]
    for col in zero_cols:
        df[col] = df[col].replace(0, np.nan)
        df[col] = df[col].fillna(df[col].median())
        
    # Features matching frontend: glucose, bmi, bp, pedigree, age, pregnancies
    features = ["glucose", "bmi", "bp", "pedigree", "age", "pregnancies"]
    X = df[features].astype(float)
    y = df["target"].astype(int)
    return X, y

def load_clean_cancer():
    # Breast Cancer (Wisconsin) loads from built-in scikit-learn
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    # In scikit-learn breast cancer: 0 = malignant, 1 = benign.
    # We invert it: 1 = risk (malignant), 0 = normal (benign)
    df['target'] = 1 - df['target']
    
    # Features matching frontend: mean radius, mean texture, mean perimeter, mean area, mean smoothness, mean concavity
    features_map = {
        "mean radius": "mean_radius",
        "mean texture": "mean_texture",
        "mean perimeter": "mean_perimeter",
        "mean area": "mean_area",
        "mean smoothness": "mean_smoothness",
        "mean concavity": "mean_concavity"
    }
    
    selected_cols = []
    rename_dict = {}
    for original, renamed in features_map.items():
        # Find exact sklearn feature name matching the descriptor
        sklearn_col = [c for c in df.columns if c.startswith(original)][0]
        selected_cols.append(sklearn_col)
        rename_dict[sklearn_col] = renamed
        
    df_selected = df[selected_cols].rename(columns=rename_dict)
    X = df_selected.astype(float)
    y = df["target"].astype(int)
    return X, y

def train_and_evaluate():
    download_data()
    
    loaders = {
        "heart": load_clean_heart,
        "diabetes": load_clean_diabetes,
        "cancer": load_clean_cancer
    }
    
    metrics_log = {}
    
    for name, loader in loaders.items():
        print(f"\n--- Training Engine: {name.upper()} CLASS ---")
        X, y = loader()
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Fit and save scaler
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        joblib.dump(scaler, f"models/scaler_{name}.joblib")
        
        metrics_log[name] = {}
        
        # Initialize ML Classifier Algorithms
        classifiers = {
            "logistic": LogisticRegression(max_iter=1000, random_state=42),
            "svm": SVC(probability=True, kernel="rbf", random_state=42),
            "randomforest": RandomForestClassifier(n_estimators=100, random_state=42),
            "xgboost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
        }
        
        for algo_name, clf in classifiers.items():
            # Standard scale for Linear models & SVM. Random Forest & XGBoost are tree-based and don't strictly require it, 
            # but scaling is fine and simplifies our backend pipeline structure!
            clf.fit(X_train_scaled, y_train)
            
            # Predict and evaluate
            y_pred = clf.predict(X_test_scaled)
            # Probability score
            if hasattr(clf, "predict_proba"):
                y_prob = clf.predict_proba(X_test_scaled)[:, 1]
            else:
                y_prob = clf.decision_function(X_test_scaled)
                # scale to [0, 1]
                y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-6)
                
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            auc = roc_auc_score(y_test, y_prob)
            
            # Calculate Feature Importances (Permutation importance for algorithm-agnostic evaluation)
            print(f"Calculating feature importances for {algo_name}...")
            r = permutation_importance(clf, X_test_scaled, y_test, n_repeats=10, random_state=42)
            importances = {}
            for i, col in enumerate(X.columns):
                importances[col] = float(max(0, r.importances_mean[i]))
            
            # Normalize importances to sum to 1.0
            sum_imp = sum(importances.values())
            if sum_imp > 0:
                importances = {k: v / sum_imp for k, v in importances.items()}
            else:
                importances = {k: 1.0 / len(importances) for k in importances.keys()}
                
            # Log metrics
            metrics_log[name][algo_name] = {
                "accuracy": float(acc),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "roc_auc": float(auc),
                "feature_importances": importances
            }
            
            # Save classifier object
            model_path = f"models/model_{name}_{algo_name}.joblib"
            joblib.dump(clf, model_path)
            print(f"Saved {algo_name} model. Test Accuracy: {acc:.4f}, AUC: {auc:.4f}")
            
    # Save validation metrics log to file
    with open("models/metrics.json", "w") as f:
        json.dump(metrics_log, f, indent=4)
    print("\n--- Training complete. Metrics saved to models/metrics.json ---")

if __name__ == "__main__":
    train_and_evaluate()
