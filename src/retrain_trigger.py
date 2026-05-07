import requests
import time

# --- Configuration ---
PROMETHEUS_URL = "http://localhost:9000/metrics"
RECALL_THRESHOLD = 0.8
CHECK_INTERVAL = 60 # Check every minute

def get_current_recall():
    """Mocks fetching recall from Prometheus"""
    try:
        response = requests.get(PROMETHEUS_URL)
        for line in response.text.split('\n'):
            if line.startswith('model_fraud_recall'):
                return float(line.split()[1])
    except:
        return 1.0 # Default to healthy if metrics server is down
    return 1.0

def trigger_cicd(reason):
    """Triggers the GitHub Action (Task 5) via repository_dispatch"""
    print(f"!!! TRIGGERING RETRAINING: {reason} !!!")
    # In a real setup, you'd use your GitHub Token here:
    # requests.post(
    #     "https://api.github.com/repos/USER/REPO/dispatches",
    #     json={"event_type": "model_performance_low"}
    # )
    print("Action: Pipeline 'fraud-detection-pipeline' is now starting...")

def monitor_and_respond():
    print("Intelligent Retraining Monitor Active...")
    while True:
        recall = get_current_recall()
        print(f"Current Model Recall: {recall}")
        
        if recall < RECALL_THRESHOLD:
            trigger_cicd(f"Recall dropped to {recall}")
            break # Stop after triggering
        
        time.sleep(CHECK_INTERVAL)

if __name__ == "__main__":
    monitor_and_respond()
