from fastapi import FastAPI
import pickle
import pandas as pd
import os
import time
from prometheus_client import Counter, Histogram, Gauge, start_http_server

app = FastAPI(title="Fraud Detection Inference API")

# --- Prometheus Metrics ---
REQUEST_COUNT = Counter("api_requests_total", "Total number of API requests")
REQUEST_LATENCY = Histogram("api_request_duration_seconds", "Latency of API requests")
FRAUD_DETECTED = Counter("fraud_cases_detected_total", "Total fraud cases detected")
MODEL_CONFIDENCE = Gauge("model_prediction_confidence", "Confidence score of the latest prediction")
RECALL_GAUGE = Gauge("model_fraud_recall", "Current fraud recall rate")
DRIFT_GAUGE = Gauge("data_drift_score", "Score representing data distribution shift")
# ---------------------------

# Path to the deployed model
MODEL_PATH = "models/best_model.pkl"

# Start Prometheus metrics server on port 9090
start_http_server(9000)

@app.get("/")
def read_root():
    return {"message": "Fraud Detection Inference API is running", "docs": "/docs", "metrics": "http://localhost:9000/metrics"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: dict):
    start_time = time.time()
    REQUEST_COUNT.inc()
    
    if not os.path.exists(MODEL_PATH):
        return {"error": "Model not found. Deploy a model first."}
    
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    
    # Convert input to DataFrame
    df = pd.DataFrame([data])
    
    # Prediction with confidence
    prediction = model.predict(df)
    prob = model.predict_proba(df)[:, 1][0]
    
    # Update Metrics
    MODEL_CONFIDENCE.set(prob)
    if prediction[0] == 1:
        FRAUD_DETECTED.inc()
        
    duration = time.time() - start_time
    REQUEST_LATENCY.observe(duration)
    
    return {"isFraud": int(prediction[0]), "confidence": float(prob)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
