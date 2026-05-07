import kfp
from kfp import dsl
from kfp.dsl import component, Output, Dataset, Input, Metrics, Model

@component(packages_to_install=["pandas", "scikit-learn"])
def data_ingestion(dataset: Output[Dataset]):
    import pandas as pd
    from sklearn.datasets import load_breast_cancer
    
    # Load Breast Cancer Wisconsin dataset
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    # Save to KFP artifact
    df.to_csv(dataset.path, index=False)

@component(packages_to_install=["pandas", "scikit-learn"])
def data_preprocessing(input_dataset: Input[Dataset], train_dataset: Output[Dataset], test_dataset: Output[Dataset]):
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    
    # Load data
    df = pd.read_csv(input_dataset.path)
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Re-combine for artifact passing
    train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    train_df['target'] = y_train.values
    test_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    test_df['target'] = y_test.values
    
    train_df.to_csv(train_dataset.path, index=False)
    test_df.to_csv(test_dataset.path, index=False)

@component(packages_to_install=["pandas", "scikit-learn", "numpy"])
def train_svm(train_dataset: Input[Dataset], model: Output[Model]):
    import pandas as pd
    import numpy as np
    import pickle
    from sklearn.svm import SVC
    
    df = pd.read_csv(train_dataset.path)
    X_train = df.drop('target', axis=1)
    y_train = df['target']
    
    # Task 3: SVM + Optimization (Simple Particle Swarm Optimization simulation for C)
    print("Running Simple PSO for SVM optimization...")
    best_score = -1
    best_params = {'C': 1.0}
    
    # PSO parameters
    n_particles = 5
    n_iterations = 3
    particles = np.random.uniform(0.1, 10, (n_particles, 1)) 
    
    for _ in range(n_iterations):
        for i in range(n_particles):
            C_val = max(0.1, particles[i][0])
            clf = SVC(C=C_val, probability=True, random_state=42)
            clf.fit(X_train, y_train)
            score = clf.score(X_train, y_train)
            if score > best_score:
                best_score = score
                best_params['C'] = C_val
                
    clf = SVC(**best_params, probability=True, random_state=42)
    clf.fit(X_train, y_train)
    
    with open(model.path, 'wb') as f:
        pickle.dump(clf, f)

@component(packages_to_install=["pandas", "scikit-learn"])
def train_rf(train_dataset: Input[Dataset], model: Output[Model]):
    import pandas as pd
    import pickle
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import SelectFromModel
    
    df = pd.read_csv(train_dataset.path)
    X_train = df.drop('target', axis=1)
    y_train = df['target']
    
    # Task 3: Random Forest + Feature Selection
    print("Applying Feature Selection for Random Forest...")
    selector = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))
    selector.fit(X_train, y_train)
    X_train_selected = selector.transform(X_train)
    
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train_selected, y_train)
    
    # We need to save both the selector and the classifier
    with open(model.path, 'wb') as f:
        pickle.dump({'selector': selector, 'classifier': clf}, f)

@component(packages_to_install=["pandas", "scikit-learn", "numpy"])
def train_nn(train_dataset: Input[Dataset], model: Output[Model]):
    import pandas as pd
    import numpy as np
    import pickle
    from sklearn.neural_network import MLPClassifier
    
    df = pd.read_csv(train_dataset.path)
    X_train = df.drop('target', axis=1)
    y_train = df['target']
    
    # Task 3: Neural Network + Metaheuristics (Simple Genetic Algorithm simulation)
    print("Running Simple GA for Neural Network optimization...")
    population = [10, 20, 30, 40, 50]
    best_hidden = 10
    best_score = -1
    
    for size in population:
        clf = MLPClassifier(hidden_layer_sizes=(size,), max_iter=200, random_state=42)
        clf.fit(X_train, y_train)
        score = clf.score(X_train, y_train)
        if score > best_score:
            best_score = score
            best_hidden = size
            
    clf = MLPClassifier(hidden_layer_sizes=(best_hidden,), max_iter=500, random_state=42)
    clf.fit(X_train, y_train)
    
    with open(model.path, 'wb') as f:
        pickle.dump(clf, f)

@component(packages_to_install=["pandas", "scikit-learn"])
def evaluate_model(test_dataset: Input[Dataset], model: Input[Model], metrics: Output[Metrics]):
    import pandas as pd
    import pickle
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    df = pd.read_csv(test_dataset.path)
    X_test = df.drop('target', axis=1)
    y_test = df['target']
    
    # Load model
    with open(model.path, 'rb') as f:
        data = pickle.load(f)
        
    if isinstance(data, dict) and 'selector' in data:
        X_test = data['selector'].transform(X_test)
        clf = data['classifier']
    else:
        clf = data
        
    y_pred = clf.predict(X_test)
        
    metrics.log_metric("accuracy", float(accuracy_score(y_test, y_pred)))
    metrics.log_metric("precision", float(precision_score(y_test, y_pred, average='weighted')))
    metrics.log_metric("recall", float(recall_score(y_test, y_pred, average='weighted')))
    metrics.log_metric("f1_score", float(f1_score(y_test, y_pred, average='weighted')))

@dsl.pipeline(name="breast-cancer-baseline-pipeline", description="Baseline pipeline for ML Ops Assignment 3 Tasks 2 & 3")
def breast_cancer_pipeline():
    # 1. Ingestion
    ingest_task = data_ingestion()
    
    # 2. Preprocessing
    preprocess_task = data_preprocessing(input_dataset=ingest_task.outputs['dataset'])
    
    # 3. Model Training - SVM (Optimized)
    svm_task = train_svm(train_dataset=preprocess_task.outputs['train_dataset'])
    
    # 4. Evaluation - SVM
    evaluate_model(
        test_dataset=preprocess_task.outputs['test_dataset'],
        model=svm_task.outputs['model']
    ).set_display_name("Evaluate SVM (PSO)")
    
    # 3. Model Training - Random Forest (FS)
    rf_task = train_rf(train_dataset=preprocess_task.outputs['train_dataset'])
    
    # 4. Evaluation - Random Forest
    evaluate_model(
        test_dataset=preprocess_task.outputs['test_dataset'],
        model=rf_task.outputs['model']
    ).set_display_name("Evaluate Random Forest (FS)")
    
    # 3. Model Training - Neural Network (GA)
    nn_task = train_nn(train_dataset=preprocess_task.outputs['train_dataset'])
    
    # 4. Evaluation - Neural Network
    evaluate_model(
        test_dataset=preprocess_task.outputs['test_dataset'],
        model=nn_task.outputs['model']
    ).set_display_name("Evaluate Neural Network (GA)")

if __name__ == '__main__':
    kfp.compiler.Compiler().compile(
        pipeline_func=breast_cancer_pipeline,
        package_path='baseline_pipeline.yaml'
    )
