
import pandas as pd
import os

df = pd.read_csv(
    "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

new_employees = df.drop(
    columns=["Attrition"]
).copy()

new_employees = new_employees.head(10).copy()

os.makedirs("data", exist_ok=True)

new_employees.to_csv(
    "data/new_employees.csv",
    index=False
)

print("New employee CSV created successfully!")
print("Number of employees:", len(new_employees))
print("\nSample data:")
print(new_employees.head())
