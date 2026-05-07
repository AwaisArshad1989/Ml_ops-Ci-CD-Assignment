import kfp
from kfp.client import Client
import time

def run_all_experiments():
    # Connect to the local Kubeflow Pipelines instance via port-forwarding
    print("Connecting to Kubeflow Pipelines...")
    client = Client(host='http://127.0.0.1:8080')
    
    # Task 8: Pipeline Versioning
    # We will upload the baseline and the parameterized pipelines
    print("Uploading pipelines...")
    try:
        baseline_pipeline = client.upload_pipeline(
            pipeline_package_path='baseline_pipeline.yaml',
            pipeline_name='Breast Cancer Pipeline',
            description='Baseline Models'
        )
        pipeline_id = baseline_pipeline.pipeline_id
    except Exception as e:
        print("Pipeline may already exist, fetching it...")
        pipeline_id = client.get_pipeline_id('Breast Cancer Pipeline')
        
    try:
        parameterized_version = client.upload_pipeline_version(
            pipeline_package_path='parameterized_pipeline.yaml',
            pipeline_version_name='v2-parameterized',
            pipeline_id=pipeline_id
        )
    except Exception as e:
        print("Version might already exist.", e)

    experiment_name = 'ML Ops Assignment 3 Experiments'
    experiment = client.create_experiment(name=experiment_name, description='All tasks experiments')

    print("Submitting Baseline Runs (Task 3)...")
    # Actually, baseline doesn't take parameters, it runs all 3 models internally.
    client.run_pipeline(
        experiment_id=experiment.experiment_id,
        job_name='baseline-run',
        pipeline_package_path='baseline_pipeline.yaml'
    )
    
    print("Submitting Parameterized Runs (Task 4 & 6)...")
    # Different configurations including Task 6 (Optimization Study with Scaling)
    configs = [
        {"model_type": "SVM", "hyperparameters": "{'C': 1.0}", "scaling_method": "Standard"},
        {"model_type": "SVM", "hyperparameters": "{'C': 10.0}", "scaling_method": "MinMax"},
        {"model_type": "Random Forest", "hyperparameters": "{'n_estimators': 50}", "scaling_method": "Standard"},
        {"model_type": "Random Forest", "hyperparameters": "{'n_estimators': 200}", "scaling_method": "MinMax"},
        {"model_type": "Neural Network", "hyperparameters": "{'max_iter': 500}", "scaling_method": "Standard"}
    ]
    
    for i, config in enumerate(configs):
        client.run_pipeline(
            experiment_id=experiment.experiment_id,
            job_name=f'param-run-{config["model_type"].replace(" ", "-")}-{i}',
            pipeline_package_path='parameterized_pipeline.yaml',
            params=config
        )

    # Task 7: Reproducibility Analysis
    print("Submitting Reproducibility Runs (Task 7)...")
    for i in range(2):
        client.run_pipeline(
            experiment_id=experiment.experiment_id,
            job_name=f'reproducibility-run-{i}',
            pipeline_package_path='parameterized_pipeline.yaml',
            params={"model_type": "SVM", "hyperparameters": "{'C': 1.0}", "scaling_method": "Standard"}
        )

    # Task 9: Scalable Deployment Simulation
    print("Submitting Parallel Runs for Scalability Simulation (Task 9)...")
    for i in range(3):
        client.run_pipeline(
            experiment_id=experiment.experiment_id,
            job_name=f'parallel-scaling-run-{i}',
            pipeline_package_path='parameterized_pipeline.yaml',
            params={"model_type": "Random Forest", "hyperparameters": "{'n_estimators': 100}"}
        )
        
    print("All experiments submitted successfully! Please check the Kubeflow Dashboard.")

if __name__ == '__main__':
    run_all_experiments()
