import pandas as pd
import numpy as np

np.random.seed(99)
n_rows = 500

data = {
    "Account_No": [f"VZ-{10000 + i}" for i in range(n_rows)],
    "Months_With_Us": np.random.randint(1, 72, n_rows),
    "Plan_Type": np.random.choice(["Monthly", "12-Month", "24-Month"], n_rows, p=[0.5, 0.25, 0.25]),
    "Billing_Type": np.random.choice(["Auto-Credit", "Auto-Bank", "Paper-Invoice", "E-Invoice"], n_rows),
    "Broadband": np.random.choice(["Fiber", "Copper", "None"], n_rows, p=[0.4, 0.4, 0.2]),
    "Cyber_Protect": np.random.choice(["Yes", "No"], n_rows),
    "IT_Helpdesk": np.random.choice(["Yes", "No"], n_rows),
}

df = pd.DataFrame(data)

# Create realistic financial numbers based on services
base_charge = 20
df["Recurring_Charge"] = base_charge + (df["Broadband"] != "None") * 30 + (df["Cyber_Protect"] == "Yes") * 10 + (df["IT_Helpdesk"] == "Yes") * 10
df["Recurring_Charge"] = df["Recurring_Charge"] + np.random.normal(0, 5, n_rows)
df["Recurring_Charge"] = df["Recurring_Charge"].round(2)
df["Lifetime_Value"] = (df["Recurring_Charge"] * df["Months_With_Us"] * np.random.uniform(0.9, 1.1, n_rows)).round(2)

# Generate a synthetic "Left_Company" flag just so they can compare accuracy if they want
churn_prob = 0.1 + (df["Plan_Type"] == "Monthly") * 0.3 + (df["IT_Helpdesk"] == "No") * 0.1
df["Left_Company"] = (np.random.rand(n_rows) < churn_prob).astype(int)

df.to_csv("verizon_unseen_data.csv", index=False)
print("Created verizon_unseen_data.csv")
