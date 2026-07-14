import os
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)  # Enable Cross-Origin Resource Sharing for frontend compatibility

# Cache loaded scalers and models to speed up inference
models_cache = {}
scalers_cache = {}

def get_scaler(model_name):
    if model_name not in scalers_cache:
        scaler_path = f"models/scaler_{model_name}.joblib"
        if os.path.exists(scaler_path):
            scalers_cache[model_name] = joblib.load(scaler_path)
        else:
            return None
    return scalers_cache[model_name]

def get_model(model_name, algo_name):
    cache_key = f"{model_name}_{algo_name}"
    if cache_key not in models_cache:
        model_path = f"models/model_{model_name}_{algo_name}.joblib"
        if os.path.exists(model_path):
            models_cache[cache_key] = joblib.load(model_path)
        else:
            return None
    return models_cache[cache_key]

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "service": "Aegis Inference Server"}), 200

@app.route("/metrics", methods=["GET"])
def get_metrics():
    metrics_path = "models/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            data = json.load(f)
        return jsonify(data), 200
    else:
        return jsonify({"error": "Models metrics file not found. Run train.py first."}), 404

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json() or {}
    
    model_name = data.get("model")
    algo_name = data.get("algorithm")
    features = data.get("features", {})
    
    if not model_name or not algo_name or not features:
        return jsonify({"error": "Missing required fields: model, algorithm, features"}), 400
        
    scaler = get_scaler(model_name)
    model = get_model(model_name, algo_name)
    
    if not scaler or not model:
        return jsonify({"error": f"Model or Scaler not found for {model_name} / {algo_name}. Run train.py first."}), 404
        
    try:
        # Arrange features in the correct training order
        # For scaling, we need to extract feature values in the exact same list sequence
        # index.html sliders and train.py use specific columns
        if model_name == "heart":
            ordered_keys = ["age", "trestbps", "chol", "thalach", "oldpeak", "cp", "exang"]
        elif model_name == "diabetes":
            ordered_keys = ["glucose", "bmi", "bp", "pedigree", "age", "pregnancies"]
        elif model_name == "cancer":
            ordered_keys = ["mean_radius", "mean_texture", "mean_perimeter", "mean_area", "mean_smoothness", "mean_concavity"]
        else:
            return jsonify({"error": f"Unknown model type: {model_name}"}), 400
            
        # Verify all feature values exist
        input_list = []
        for key in ordered_keys:
            if key not in features:
                return jsonify({"error": f"Missing biomarker feature: {key}"}), 400
            input_list.append(float(features[key]))
            
        # Convert to numpy and reshape for prediction
        features_arr = np.array(input_list).reshape(1, -1)
        
        # Scale features
        scaled_features = scaler.transform(features_arr)
        
        # Run inference
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(scaled_features)[0][1]
        else:
            # Fallback for models without direct probability
            prob = float(model.predict(scaled_features)[0])
            
        risk_percent = float(prob)
        
        return jsonify({
            "model": model_name,
            "algorithm": algo_name,
            "probability": risk_percent,
            "prediction": int(risk_percent >= 0.5)
        }), 200
        
    except Exception as e:
        return jsonify({"error": f"Inference execution failed: {str(e)}"}), 500

if __name__ == "__main__":
    # Standard local Flask execution
    app.run(host="127.0.0.1", port=5000, debug=True)
