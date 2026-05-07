import kfp
from kfp import dsl
from kfp.dsl import component, Output, Dataset, Input, Metrics, Model

@component(
    packages_to_install=["pandas", "numpy", "scikit-learn"],
    base_image='python:3.11'
)
def data_ingestion(dataset: Output[Dataset]):
    import pandas as pd
    import numpy as np
    
    # Simulating IEEE CIS Fraud Detection dataset structure
    # In a real scenario, this would load from a data source or Kaggle
    data = {
        'TransactionID': range(1000),
        'TransactionAmt': np.random.uniform(1, 1000, 1000),
        'ProductCD': np.random.choice(['W', 'H', 'C', 'S', 'R'], 1000),
        'card1': np.random.randint(1000, 20000, 1000),
        'card2': np.random.uniform(100, 600, 1000),
        'addr1': np.random.uniform(100, 500, 1000),
        'P_emaildomain': np.random.choice(['gmail.com', 'yahoo.com', 'anonymous.com', np.nan], 1000),
        'isFraud': np.random.choice([0, 1], 1000, p=[0.95, 0.05])
    }
    df = pd.DataFrame(data)
    df.to_csv(dataset.path, index=False)

@component(
    packages_to_install=["pandas"],
    base_image='python:3.11'
)
def data_validation(input_dataset: Input[Dataset], validated_dataset: Output[Dataset]):
    import pandas as pd
    df = pd.read_csv(input_dataset.path)
    
    # Validation logic
    if 'isFraud' not in df.columns:
        raise ValueError("Missing target column 'isFraud'")
    
    print(f"Validation successful. Dataset contains {len(df)} records.")
    df.to_csv(validated_dataset.path, index=False)

@component(
    packages_to_install=["pandas", "scikit-learn"],
    base_image='python:3.11'
)
def data_preprocessing(input_dataset: Input[Dataset], preprocessed_dataset: Output[Dataset]):
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.experimental import enable_iterative_imputer
    from sklearn.impute import IterativeImputer
    
    df = pd.read_csv(input_dataset.path)
    
    # Task 2 Requirement: Advanced Missing Value Strategy (Iterative Imputer)
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns.drop(['isFraud', 'TransactionID'], errors='ignore')
    cat_cols = df.select_dtypes(include=['object']).columns
    
    # Advanced Numerical: Iterative Imputation (MICE)
    num_imputer = IterativeImputer(random_state=42)
    df[num_cols] = num_imputer.fit_transform(df[num_cols])
    
    # Categorical: 'Unknown' for missing
    cat_imputer = SimpleImputer(strategy='constant', fill_value='unknown')
    df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])
    
    df.to_csv(preprocessed_dataset.path, index=False)

@component(
    packages_to_install=["pandas", "scikit-learn", "category_encoders"],
    base_image='python:3.11'
)
def feature_engineering(input_dataset: Input[Dataset], train_dataset: Output[Dataset], test_dataset: Output[Dataset]):
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from category_encoders import TargetEncoder
    
    df = pd.read_csv(input_dataset.path)
    
    # Task 2 Requirement: High-cardinality features & Target Encoding
    # We'll use target encoding for P_emaildomain and card1
    high_card_cols = ['P_emaildomain', 'card1']
    target_enc = TargetEncoder(cols=high_card_cols)
    
    # Split first to avoid data leakage in target encoding
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['isFraud'], random_state=42)
    
    train_df[high_card_cols] = target_enc.fit_transform(train_df[high_card_cols], train_df['isFraud'])
    test_df[high_card_cols] = target_enc.transform(test_df[high_card_cols])
    
    # Standard Label Encoding for remaining categorical
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    for col in train_df.select_dtypes(include=['object']).columns:
        train_df[col] = le.fit_transform(train_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))
    
    train_df.to_csv(train_dataset.path, index=False)
    test_df.to_csv(test_dataset.path, index=False)

@component(
    packages_to_install=["pandas", "xgboost", "scikit-learn", "imbalanced-learn"],
    base_image='python:3.11'
)
def model_training(
    train_dataset: Input[Dataset], 
    model: Output[Model],
    imbalance_strategy: str = "scale_pos_weight"
):
    import pandas as pd
    import xgboost as xgb
    import pickle
    from imblearn.over_sampling import SMOTE
    
    df = pd.read_csv(train_dataset.path)
    X = df.drop(['isFraud', 'TransactionID'], axis=1)
    y = df['isFraud']
    
    # Task 2 Requirement: Compare 2 strategies
    if imbalance_strategy == "scale_pos_weight":
        # Strategy 1: Class Weighting
        scale_pos_weight = (len(y) - sum(y)) / sum(y)
        clf = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=42)
        clf.fit(X, y)
    elif imbalance_strategy == "smote":
        # Strategy 2: Oversampling with SMOTE
        sm = SMOTE(random_state=42)
        X_res, y_res = sm.fit_resample(X, y)
        clf = xgb.XGBClassifier(random_state=42)
        clf.fit(X_res, y_res)
    else:
        clf = xgb.XGBClassifier(random_state=42)
        clf.fit(X, y)
        
    with open(model.path, 'wb') as f:
        pickle.dump(clf, f)

@component(
    packages_to_install=["pandas", "lightgbm", "scikit-learn"],
    base_image='python:3.11'
)
def model_training_lgbm(
    train_dataset: Input[Dataset], 
    model: Output[Model],
    imbalance_strategy: str = "scale_pos_weight"
):
    import pandas as pd
    import lightgbm as lgb
    import pickle
    
    df = pd.read_csv(train_dataset.path)
    X = df.drop(['isFraud', 'TransactionID'], axis=1)
    y = df['isFraud']
    
    # Task 3 Requirement: LightGBM
    if imbalance_strategy == "scale_pos_weight":
        is_unbalance = True
        clf = lgb.LGBMClassifier(is_unbalance=is_unbalance, random_state=42)
    else:
        clf = lgb.LGBMClassifier(random_state=42)
        
    clf.fit(X, y)
    
    with open(model.path, 'wb') as f:
        pickle.dump(clf, f)

@component(
    packages_to_install=["pandas", "scikit-learn"],
    base_image='python:3.11'
)
def model_training_hybrid(train_dataset: Input[Dataset], model: Output[Model]):
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import SelectFromModel
    import pickle
    
    df = pd.read_csv(train_dataset.path)
    X = df.drop(['isFraud', 'TransactionID'], axis=1)
    y = df['isFraud']
    
    # Task 3 Requirement: Hybrid Model (RF + Feature Selection)
    selector = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))
    selector.fit(X, y)
    X_selected = selector.transform(X)
    
    clf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    clf.fit(X_selected, y)
    
    # Save both selector and classifier as a hybrid model
    hybrid_model = {'selector': selector, 'clf': clf}
    with open(model.path, 'wb') as f:
        pickle.dump(hybrid_model, f)

@component(
    packages_to_install=["pandas", "scikit-learn", "shap", "matplotlib"],
    base_image='python:3.11'
)
def model_explainability(test_dataset: Input[Dataset], model: Input[Model]):
    import pandas as pd
    import pickle
    import shap
    import matplotlib.pyplot as plt
    
    df = pd.read_csv(test_dataset.path)
    X_test = df.drop(['isFraud', 'TransactionID'], axis=1).iloc[:100] # Use small sample for SHAP
    
    with open(model.path, 'rb') as f:
        clf = pickle.load(f)
    
    # Task 9: Explainability with SHAP
    explainer = shap.Explainer(clf)
    shap_values = explainer(X_test)
    
    # Save the plot or summary
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig('shap_summary.png')
    print("SHAP analysis completed and saved.")

from typing import NamedTuple

@component(
    packages_to_install=["pandas", "scikit-learn", "xgboost", "lightgbm"],
    base_image='python:3.11'
)
def model_evaluation(
    test_dataset: Input[Dataset], 
    model: Input[Model], 
    metrics: Output[Metrics]
) -> NamedTuple('Outputs', [('recall', float), ('precision', float), ('f1', float), ('auc', float)]):
    import pandas as pd
    import pickle
    from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix
    
    df = pd.read_csv(test_dataset.path)
    X_test = df.drop(['isFraud', 'TransactionID'], axis=1)
    y_test = df['isFraud']
    
    with open(model.path, 'rb') as f:
        clf_obj = pickle.load(f)
        
    # Handle Hybrid Model (dict with selector and clf)
    if isinstance(clf_obj, dict) and 'selector' in clf_obj:
        X_test = clf_obj['selector'].transform(X_test)
        clf = clf_obj['clf']
    else:
        clf = clf_obj
        
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    
    # Task 3 Requirement: Log mandatory metrics
    metrics.log_metric("recall", float(recall))
    metrics.log_metric("precision", float(precision))
    metrics.log_metric("f1", float(f1))
    metrics.log_metric("auc-roc", float(auc))
    
    print(f"Confusion Matrix:\n{cm}")
    
    return (float(recall), float(precision), float(f1), float(auc))

@component(base_image='python:3.11')
def business_impact_analysis(
    recall: float,
    precision: float,
    model_name: str,
    cost_fn: float = 500.0, # Cost of missing a fraud (False Negative)
    cost_fp: float = 10.0    # Cost of a false alarm (False Positive)
) -> NamedTuple('Outputs', [('total_loss', float)]):
    # Simulating business impact based on metrics
    # FN = (1 - Recall) * Total Fraud Cases (Assuming ~50 cases in test set)
    # FP = (1 - Precision) * Total Predicted Fraud (Assuming ~60 cases)
    
    estimated_fn = (1.0 - recall) * 50 
    estimated_fp = (1.0 - precision) * 60 if precision > 0 else 60
    
    fraud_loss = estimated_fn * cost_fn
    alarm_cost = estimated_fp * cost_fp
    total_loss = fraud_loss + alarm_cost
    
    print(f"--- Business Impact for {model_name} ---")
    print(f"Estimated Fraud Loss (FN): ${fraud_loss}")
    print(f"Estimated False Alarm Cost (FP): ${alarm_cost}")
    print(f"Total Business Impact: ${total_loss}")
    
    return (float(total_loss),)

@component(base_image='python:3.11')
def deploy_model(model: Input[Model], recall: float):
    print(f"Deploying model with recall: {recall}")

@dsl.pipeline(
    name="fraud-detection-pipeline",
    description="Full pipeline for IEEE CIS Fraud Detection with Model Comparison"
)
def fraud_detection_pipeline(threshold: float = 0.6):
    # Task 1: Kubeflow Pipeline Design & Resource Quotas
    
    # 1. Data Ingestion
    ingest = data_ingestion().set_cpu_limit('1').set_memory_limit('2G').set_retry(3)
    
    # 2. Data Validation
    validate = data_validation(input_dataset=ingest.outputs['dataset']).set_retry(2)
    
    # 3. Data Preprocessing
    preprocess = data_preprocessing(input_dataset=validate.outputs['validated_dataset'])
    
    # 4. Feature Engineering
    features = feature_engineering(input_dataset=preprocess.outputs['preprocessed_dataset'])
    
    # 5. Model Training (Task 2, 3 & 4)
    train_xgb_standard = model_training(
        train_dataset=features.outputs['train_dataset'],
        imbalance_strategy="none"
    ).set_display_name("XGBoost (Standard)")
    
    train_xgb_weighted = model_training(
        train_dataset=features.outputs['train_dataset'],
        imbalance_strategy="scale_pos_weight"
    ).set_display_name("XGBoost (Cost-Sensitive)")
    
    train_lgbm = model_training_lgbm(
        train_dataset=features.outputs['train_dataset'],
        imbalance_strategy="scale_pos_weight"
    ).set_display_name("LightGBM Training")
    
    train_hybrid = model_training_hybrid(
        train_dataset=features.outputs['train_dataset']
    ).set_display_name("Hybrid Training")
    
    # 6. Model Evaluation & Comparison
    eval_xgb_standard = model_evaluation(
        test_dataset=features.outputs['test_dataset'],
        model=train_xgb_standard.outputs['model']
    ).set_display_name("XGBoost Standard Evaluation")
    
    eval_xgb_weighted = model_evaluation(
        test_dataset=features.outputs['test_dataset'],
        model=train_xgb_weighted.outputs['model']
    ).set_display_name("XGBoost Weighted Evaluation")
    
    eval_lgbm = model_evaluation(
        test_dataset=features.outputs['test_dataset'],
        model=train_lgbm.outputs['model']
    ).set_display_name("LightGBM Evaluation")
    
    eval_hybrid = model_evaluation(
        test_dataset=features.outputs['test_dataset'],
        model=train_hybrid.outputs['model']
    ).set_display_name("Hybrid Model Evaluation")
    
    # 7. Business Impact Analysis (Task 4)
    impact_standard = business_impact_analysis(
        recall=eval_xgb_standard.outputs['recall'],
        precision=eval_xgb_standard.outputs['precision'],
        model_name="Standard Model"
    )
    
    impact_weighted = business_impact_analysis(
        recall=eval_xgb_weighted.outputs['recall'],
        precision=eval_xgb_weighted.outputs['precision'],
        model_name="Cost-Sensitive Model"
    )
    
    # 7. Explainability (Task 9)
    model_explainability(
        test_dataset=features.outputs['test_dataset'],
        model=train_xgb_weighted.outputs['model']
    )
    
    # 8. Conditional Deployment Step (Based on best model)
    with dsl.If(eval_xgb_weighted.outputs['recall'] >= threshold):
        deploy_model(model=train_xgb_weighted.outputs['model'], recall=eval_xgb_weighted.outputs['recall'])

if __name__ == '__main__':
    kfp.compiler.Compiler().compile(
        pipeline_func=fraud_detection_pipeline,
        package_path='fraud_detection_pipeline.yaml'
    )
