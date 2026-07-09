import sqlite3
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_dummy_data(num_customers=1000, num_transactions=5000):
    np.random.seed(42)
    random.seed(42)
    
    # 1. Generate Customer Demographics
    customer_ids = range(1, num_customers + 1)
    
    demographics_data = {
        'CustomerID': customer_ids,
        'Age': np.random.randint(18, 90, size=num_customers),
        'Tenure': np.random.randint(0, 10, size=num_customers),
        'CreditScore': np.random.randint(300, 850, size=num_customers),
        'NumOfProducts': np.random.randint(1, 5, size=num_customers),
        'HasCrCard': np.random.randint(0, 2, size=num_customers),
        'IsChurn': np.random.choice([0, 1], size=num_customers, p=[0.8, 0.2]) 
    }
    
    demographics_df = pd.DataFrame(demographics_data)
    # Adding some correlation: Lower credit score and higher age have slightly higher churn
    demographics_df.loc[demographics_df['CreditScore'] < 500, 'IsChurn'] = np.random.choice([0, 1], size=len(demographics_df[demographics_df['CreditScore'] < 500]), p=[0.4, 0.6])
    demographics_df.loc[demographics_df['Age'] > 60, 'IsChurn'] = np.random.choice([0, 1], size=len(demographics_df[demographics_df['Age'] > 60]), p=[0.5, 0.5])
    
    # 2. Generate Customer Transactions
    transaction_ids = range(1, num_transactions + 1)
    locations = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'London', 'Paris', 'Tokyo', 'Sydney', 'Unknown']
    
    # Imbalance: 99% normal, 1% fraud
    is_fraud = np.random.choice([0, 1], size=num_transactions, p=[0.99, 0.01])
    
    transaction_amounts = []
    for fraud in is_fraud:
        if fraud == 1:
            transaction_amounts.append(np.random.uniform(5000, 10000))
        else:
            transaction_amounts.append(np.random.uniform(5, 1000))
            
    transactions_data = {
        'TransactionID': transaction_ids,
        'CustomerID': np.random.choice(customer_ids, size=num_transactions),
        'TransactionAmount': transaction_amounts,
        'Timestamp': [datetime.now() - timedelta(days=np.random.randint(0, 365), hours=np.random.randint(0, 24)) for _ in range(num_transactions)],
        'Location': np.random.choice(locations, size=num_transactions),
        'IsFraud': is_fraud
    }
    
    transactions_df = pd.DataFrame(transactions_data)
    
    return demographics_df, transactions_df

def setup_database(db_path='enterprise_risk.db'):
    print(f"Generating dummy data...")
    demographics_df, transactions_df = generate_dummy_data()
    
    print(f"Connecting to SQLite database at {db_path}...")
    conn = sqlite3.connect(db_path)
    
    print("Writing Customer_Demographics to database...")
    demographics_df.to_sql('Customer_Demographics', conn, if_exists='replace', index=False)
    
    print("Writing Customer_Transactions to database...")
    transactions_df.to_sql('Customer_Transactions', conn, if_exists='replace', index=False)
    
    conn.close()
    print("Database setup complete! 'enterprise_risk.db' has been created and populated.")

if __name__ == "__main__":
    setup_database()
