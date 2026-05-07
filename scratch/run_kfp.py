import kfp


def run_pipeline():
    client = kfp.Client(host='http://localhost:8888')

    pipeline_file = '/home/awais/Desktop/Ml Ops Assignment 4/fraud_detection_pipeline.yaml'
    experiment_name = 'Fraud Detection'
    run_name = 'Fraud Pipeline Run - Task 1'

    print(f"Uploading and running {pipeline_file}...")
    try:
        run_result = client.create_run_from_pipeline_package(
            pipeline_file,
            arguments={'threshold': 0.6},
            run_name=run_name,
            experiment_name=experiment_name
        )
        print(f"Run created successfully! Run ID: {run_result.run_id}")
    except Exception as e:
        print(f"Failed to create run: {e}")


if __name__ == "__main__":
    run_pipeline()
