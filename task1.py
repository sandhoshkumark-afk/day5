
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split


os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

train_df = X_train.copy()
train_df["Attrition"] = y_train

print("Dataset Shape:")
print(df.shape)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nData Types:")
print(train_df.dtypes)

print("\nMissing Values:")
print(train_df.isnull().sum())

print("\nDuplicate Rows:")
print(train_df.duplicated().sum())

print("\nClass Balance:")
print(train_df["Attrition"].value_counts())

print("\nClass Balance Percentage:")
print(train_df["Attrition"].value_counts(normalize=True) * 100)


sns.set_style("whitegrid")


plt.figure(figsize=(7, 5))
sns.countplot(
    data=train_df,
    x="Attrition",
    hue="Attrition",
    palette="Set2",
    legend=False
)
plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.savefig("outputs/chart1_attrition_distribution.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


plt.figure(figsize=(8, 5))
sns.countplot(
    data=train_df,
    x="OverTime",
    hue="Attrition",
    palette="Set1"
)
plt.title("Attrition Based on Overtime")
plt.xlabel("Overtime")
plt.ylabel("Number of Employees")
plt.legend(title="Attrition")
plt.savefig("outputs/chart2_overtime_attrition.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


plt.figure(figsize=(8, 5))
sns.boxplot(
    data=train_df,
    x="Attrition",
    y="MonthlyIncome",
    hue="Attrition",
    palette="Set2",
    legend=False
)
plt.title("Monthly Income vs Attrition")
plt.xlabel("Attrition")
plt.ylabel("Monthly Income")
plt.savefig("outputs/chart3_income_attrition.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


plt.figure(figsize=(10, 5))
sns.countplot(
    data=train_df,
    x="JobRole",
    hue="Attrition",
    palette="Set2"
)
plt.title("Attrition Based on Job Role")
plt.xlabel("Job Role")
plt.ylabel("Number of Employees")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Attrition")
plt.tight_layout()
plt.savefig("outputs/chart4_jobrole_attrition.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


plt.figure(figsize=(8, 5))
sns.boxplot(
    data=train_df,
    x="Attrition",
    y="YearsAtCompany",
    hue="Attrition",
    palette="Set3",
    legend=False
)
plt.title("Years at Company vs Attrition")
plt.xlabel("Attrition")
plt.ylabel("Years at Company")
plt.savefig("outputs/chart5_years_attrition.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


print("\nAssumptions:")
print("1. Attrition is the target variable.")
print("2. Yes represents employees who left the company.")
print("3. No represents employees who stayed in the company.")
print("4. The dataset contains more employees who stayed than employees who left.")
print("5. Training data will be used for EDA and model development.")
print("6. Testing data will remain untouched until final evaluation.")

print("\nEvaluation Metric:")
print("F1 Score will be used to evaluate the model.")
print("It balances precision and recall and is useful for imbalanced data.")

print("\nAll five EDA charts have been saved in the outputs folder.")
