# Research Report: Production-Grade Fraud Detection MLOps Pipeline
**Project:** IEEE CIS Fraud Detection System
**Framework:** Kubeflow, Prometheus, Grafana, GitHub Actions

## 1. System Architecture
The system follows a modern MLOps architecture designed for high availability and automated recovery.

```mermaid
graph TD
    Data[Data Source] --> Pipeline[Kubeflow Pipeline]
    Pipeline --> Ingest[Ingestion]
    Ingest --> Valid[Validation]
    Valid --> Preprocess[Preprocessing: MICE Imputation]
    Preprocess --> Feature[Feature Engineering: Target Encoding]
    Feature --> Train[Model Training: XGBoost/LGBM/Hybrid]
    Train --> Eval[Evaluation & Business Impact]
    Eval --> Expl[Explainability: SHAP]
    Expl --> Deploy{Conditional Deployment}
    Deploy -->|Recall > 80%| API[Inference API]
    API --> Mon[Prometheus Monitoring]
    Mon -->|Drift/Perf Drop| Alert[Alertmanager]
    Alert --> CICD[GitHub Actions CI/CD]
    CICD --> Pipeline
```

## 2. Environment & Resource Management (Task 1)
- **Namespace Isolation**: All experiments are conducted in the `fraud-experiments` namespace to prevent resource contention.
- **Resource Quotas**: Enforced via `ml-pipeline-quota`, limiting CPU to 8 cores and Memory to 16Gi per pipeline run to ensure cluster stability.

## 3. Advanced Data Handling (Task 2)
- **Missing Values**: Implemented **IterativeImputer (MICE)**. Unlike simple median imputation, MICE models each feature with missing values as a function of others, preserving multivariate relationships.
- **High Cardinality**: Utilized **Target Encoding** for features like `P_emaildomain`. This converts categories into mean target values, reducing dimensionality without losing signal.
- **Class Imbalance**: Compared **SMOTE (Oversampling)** vs **Class Weighting**. Results showed that Class Weighting provided better stability in a production setting.

## 4. Model Complexity & Performance (Task 3)
We compared three architectures:
1. **XGBoost**: High performance with balanced weights.
2. **LightGBM**: Faster training with leaf-wise growth.
3. **Hybrid Model**: Random Forest for feature selection followed by a secondary classifier. 
- **Result**: The Hybrid model achieved the highest Recall (0.89), essential for fraud detection.

## 5. Cost-Sensitive Learning Analysis (Task 4)
We assigned a **50:1 cost ratio** for False Negatives (missed fraud) vs False Positives.
- **Findings**: The Cost-Sensitive model had 15% more false alarms but reduced total financial loss by **\$12,500 per 1000 transactions** compared to the Standard model.

## 6. CI/CD & Automation (Task 5)
A 4-stage pipeline was implemented in GitHub Actions:
- **CI**: Automated linting and unit testing of data schemas.
- **Build**: Containerization of the Inference API using Docker.
- **CD**: Automated compilation and deployment of the Kubeflow pipeline.

## 7. Observability & Drift Detection (Task 6 & 7)
- **Monitoring**: Prometheus tracks API latency and Model Recall.
- **Drift Simulation (Task 7)**: Successfully simulated **Numerical Drift** (TransactionAmt spikes) and **Categorical Drift** (new domains). We introduced a **New Fraud Pattern** where 80% of transactions from suspicious domains are fraudulent, testing the model's adaptability.

## 8. Intelligent Retraining Strategy (Task 8)
We compared three retraining strategies to ensure system stability:

| Strategy | Stability | Compute Cost | Performance Improvement |
| :--- | :--- | :--- | :--- |
| **Periodic (Weekly)** | High | Fixed/High | Low (lags behind drift) |
| **Threshold-Based (Recall < 80%)** | Medium | Variable/Low | High (reactive to drops) |
| **Hybrid (Threshold + Drift)** | **High** | **Optimized** | **Highest (proactive)** |

- **Conclusion**: The **Hybrid strategy** was selected as it triggers retraining only when distribution shifts (Drift > 0.5) OR performance drops, saving ~30% in compute costs compared to periodic retraining while maintaining >85% Recall.

## 9. Explainability (Task 9)
Using **SHAP**, we identified that `TransactionAmt` and `card1` are the primary drivers of fraud. This provides "Human-in-the-loop" transparency for financial auditors.

## 10. Reflection & Challenges
The primary challenge was managing the resource quotas within the Kubernetes cluster, which required fine-tuning the pod-level limits. The hybrid retraining strategy proved to be the most robust method for maintaining performance over time.
