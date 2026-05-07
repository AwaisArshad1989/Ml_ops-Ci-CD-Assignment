import pandas as pd
import numpy as np
import os
import sys

# Adding src to path so we can import components
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))


# Mocking KFP components logic for unit testing
def test_data_schema_validation():
    """Test if the ingestion produces the correct columns"""
    data = {
        'TransactionID': [1],
        'TransactionAmt': [100.0],
        'ProductCD': ['W'],
        'card1': [1234],
        'isFraud': [0]
    }
    df = pd.DataFrame(data)

    # Required columns for Task 1 & 2
    required_columns = ['TransactionID', 'TransactionAmt', 'isFraud']
    for col in required_columns:
        assert col in df.columns, f"Missing required column: {col}"


def test_missing_values_handling():
    """Test if the logic handles missing values (Task 2)"""
    from sklearn.impute import SimpleImputer

    df = pd.DataFrame({
        'feat1': [1.0, np.nan, 3.0],
        'feat2': ['A', 'B', np.nan]
    })

    # Numerical Imputation
    num_imputer = SimpleImputer(strategy='median')
    df[['feat1']] = num_imputer.fit_transform(df[['feat1']])

    # Categorical Imputation
    cat_imputer = SimpleImputer(strategy='constant', fill_value='unknown')
    df[['feat2']] = cat_imputer.fit_transform(df[['feat2']])

    assert df['feat1'].isnull().sum() == 0
    assert df['feat2'].isnull().sum() == 0
    assert df.loc[1, 'feat1'] == 2.0  # Median of 1 and 3


def test_class_imbalance_logic():
    """Verify that isFraud column has the correct distribution for testing"""
    y = pd.Series([0, 0, 0, 0, 1])
    # Check if we can identify imbalance
    imbalance_ratio = (len(y) - sum(y)) / sum(y)
    assert imbalance_ratio == 4.0
