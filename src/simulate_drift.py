import pandas as pd
import numpy as np

def generate_drifted_data(scenario='all', output_path='data/drifted_data.csv'):
    np.random.seed(42)
    n_samples = 1000
    
    # Base Data
    data = {
        'TransactionID': range(2000, 2000 + n_samples),
        'TransactionAmt': np.random.uniform(1, 1000, n_samples),
        'ProductCD': np.random.choice(['W', 'H', 'C', 'S', 'R'], n_samples),
        'card1': np.random.randint(1000, 20000, n_samples),
        'card2': np.random.uniform(100, 600, n_samples),
        'addr1': np.random.uniform(100, 500, n_samples),
        'P_emaildomain': np.random.choice(['gmail.com', 'yahoo.com'], n_samples),
        'isFraud': np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    }
    
    df = pd.DataFrame(data)
    
    # Task 7: Time-based drift (Adding timestamp)
    df['timestamp'] = pd.date_range(start='2026-06-01', periods=n_samples, freq='H')
    
    if scenario == 'numerical' or scenario == 'all':
        # Scenario 1: Feature distribution shift (Massive jump in transaction amounts)
        print("Simulating Numerical Drift: Increasing Transaction Amounts...")
        df['TransactionAmt'] = df['TransactionAmt'] * 10
        
    if scenario == 'categorical' or scenario == 'all':
        # Scenario 2: Categorical shift (New suspicious domains)
        print("Simulating Categorical Drift: Adding new email domains...")
        df['P_emaildomain'] = np.random.choice(['hacker.com', 'proxy.net', 'anonymous.io'], n_samples)
        
        # Task 7: New Fraud Patterns (New domains are 80% likely to be fraud)
        print("Simulating New Fraud Pattern: High fraud rate in new domains...")
        df['isFraud'] = np.where(df['P_emaildomain'].isin(['hacker.com', 'proxy.net']), 
                                 np.random.choice([0, 1], n_samples, p=[0.2, 0.8]), 
                                 df['isFraud'])
        
    if scenario == 'missing' or scenario == 'all':
        # Scenario 3: Missing value spikes
        print("Simulating Data Quality Drift: Spiking missing values in addr1...")
        df.loc[df.sample(frac=0.5).index, 'addr1'] = np.nan
        
    df.to_csv(output_path, index=False)
    print(f"--- Task 7 Success: Realistic Drifted dataset ({scenario}) saved to {output_path} ---")

if __name__ == "__main__":
    import os
    os.makedirs('data', exist_ok=True)
    generate_drifted_data(scenario='all')
