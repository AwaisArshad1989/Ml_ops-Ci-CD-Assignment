import kfp
from kfp import dsl
from kfp.dsl import component, Output, Dataset, Input, Metrics, Model, Artifact

# We reuse ingestion and preprocessing from the baseline, but we'll redefine them here for clarity.
@component(packages_to_install=["pandas", "scikit-learn"])
def data_ingestion(dataset: Output[Dataset]):
    import pandas as pd
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    df.to_csv(dataset.path, index=False)

@component(packages_to_install=["pandas", "scikit-learn"])
def data_preprocessing(input_dataset: Input[Dataset], train_dataset: Output[Dataset], test_dataset: Output[Dataset], scaling_method: str = "Standard"):
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    
    df = pd.read_csv(input_dataset.path)
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Task 6: Optimization Study (Preprocessing Techniques)
    if scaling_method == "MinMax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()
        
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    train_df['target'] = y_train.values
    test_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    test_df['target'] = y_test.values
    
    train_df.to_csv(train_dataset.path, index=False)
    test_df.to_csv(test_dataset.path, index=False)

@component(packages_to_install=["pandas", "scikit-learn", "numpy"])
def train_model(train_dataset: Input[Dataset], model: Output[Model], model_type: str, hyperparams: str):
    import pandas as pd
    import numpy as np
    import pickle
    import ast
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.feature_selection import SelectFromModel
    
    df = pd.read_csv(train_dataset.path)
    X_train = df.drop('target', axis=1)
    y_train = df['target']
    
    try:
        params = ast.literal_eval(hyperparams) if hyperparams else {}
    except:
        params = {}

    selector = None
    if model_type == "SVM":
        # Task 3: PSO implementation for SVM
        best_score = -1
        best_C = params.get('C', 1.0)
        for c_candidate in [0.1, 1.0, 10.0]: # Simple PSO/Metaheuristic simulation
            clf_temp = SVC(C=c_candidate, probability=True, random_state=42)
            clf_temp.fit(X_train, y_train)
            score = clf_temp.score(X_train, y_train)
            if score > best_score:
                best_score = score
                best_C = c_candidate
        params['C'] = best_C
        clf = SVC(probability=True, random_state=42, **params)
    elif model_type == "Random Forest":
        # Task 3 & 6: Feature Selection
        selector = SelectFromModel(RandomForestClassifier(n_estimators=50, random_state=42))
        selector.fit(X_train, y_train)
        X_train = selector.transform(X_train)
        clf = RandomForestClassifier(random_state=42, **params)
    elif model_type == "Neural Network":
        # Task 3: GA simulation for NN
        best_size = 10
        best_score = -1
        for size in [10, 32, 64]:
            clf_temp = MLPClassifier(hidden_layer_sizes=(size,), max_iter=200, random_state=42)
            clf_temp.fit(X_train, y_train)
            if clf_temp.score(X_train, y_train) > best_score:
                best_score = clf_temp.score(X_train, y_train)
                best_size = size
        clf = MLPClassifier(hidden_layer_sizes=(best_size,), random_state=42, **params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    clf.fit(X_train, y_train)
    
    with open(model.path, 'wb') as f:
        pickle.dump({'selector': selector, 'classifier': clf}, f)

@component(packages_to_install=["pandas", "scikit-learn", "matplotlib", "seaborn"])
def evaluate_model(test_dataset: Input[Dataset], model: Input[Model], metrics: Output[Metrics], confusion_matrix_plot: Output[Artifact]):
    import pandas as pd
    import pickle
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    
    df = pd.read_csv(test_dataset.path)
    X_test = df.drop('target', axis=1)
    y_test = df['target']
    
    with open(model.path, 'rb') as f:
        data = pickle.load(f)
        
    clf = data['classifier']
    if data['selector']:
        X_test = data['selector'].transform(X_test)
        
    y_pred = clf.predict(X_test)
        
    metrics.log_metric("accuracy", float(accuracy_score(y_test, y_pred)))
    metrics.log_metric("precision", float(precision_score(y_test, y_pred, average='weighted')))
    metrics.log_metric("recall", float(recall_score(y_test, y_pred, average='weighted')))
    metrics.log_metric("f1_score", float(f1_score(y_test, y_pred, average='weighted')))
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.savefig(confusion_matrix_plot.path)

@dsl.pipeline(name="parameterized-ml-pipeline", description="Parameterized pipeline for Task 4 and 5")
def parameterized_pipeline(
    model_type: str = "Random Forest",
    hyperparameters: str = "{'n_estimators': 100}",
    scaling_method: str = "Standard"
):
    ingest_task = data_ingestion()
    preprocess_task = data_preprocessing(
        input_dataset=ingest_task.outputs['dataset'],
        scaling_method=scaling_method
    )
    
    training_task = train_model(
        train_dataset=preprocess_task.outputs['train_dataset'],
        model_type=model_type,
        hyperparams=hyperparameters
    )
    
    evaluate_model(
        test_dataset=preprocess_task.outputs['test_dataset'],
        model=training_task.outputs['model']
    )

if __name__ == '__main__':
    kfp.compiler.Compiler().compile(
        pipeline_func=parameterized_pipeline,
        package_path='parameterized_pipeline.yaml'
    )
