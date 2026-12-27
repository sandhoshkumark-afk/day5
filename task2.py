
import os
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/WA_Fn-UseC_-HR-Employee-Attrition.csv")

X = df.drop("Attrition", axis=1)
y = df["Attrition"].map({"No": 0, "Yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


def create_features(data):
    data = data.copy()

    data["TenureGroup"] = pd.cut(
        data["YearsAtCompany"],
        bins=[-1, 2, 5, 10, float("inf")],
        labels=["New", "Medium", "Experienced", "Senior"]
    )

    data["CareerOutsideYears"] = (
        data["TotalWorkingYears"] - data["YearsAtCompany"]
    )

    data["IncomePerJobLevel"] = (
        data["MonthlyIncome"] / data["JobLevel"]
    )

    data["PromotionGapRatio"] = (
        data["YearsSinceLastPromotion"] /
        (data["YearsAtCompany"] + 1)
    )

    data["OverTimeFlag"] = (
        data["OverTime"].map({"Yes": 1, "No": 0})
    )

    data = data.drop(columns=["EmployeeNumber"])

    return data


X_train = create_features(X_train)
X_test = create_features(X_test)


numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()


numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])


preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])


rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])


models = {
    "Logistic Regression": logistic_pipeline,
    "Random Forest": rf_pipeline
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


results = []

for name, model in models.items():

    print("\nTraining:", name)

    start_time = time.time()

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "roc_auc": "roc_auc",
            "f1": "f1"
        },
        n_jobs=-1
    )

    execution_time = time.time() - start_time

    roc_auc = scores["test_roc_auc"].mean()
    f1 = scores["test_f1"].mean()

    results.append({
        "Model": name,
        "CV ROC-AUC": roc_auc,
        "CV F1": f1
    })

    print("CV ROC-AUC:", round(roc_auc, 4))
    print("CV F1:", round(f1, 4))
    print("Execution Time:", round(execution_time, 2), "seconds")


results_df = pd.DataFrame(results)

print("\nModel Comparison")
print(results_df.round(4).to_string(index=False))


results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


print("\nResults table saved successfully.")
print("File: outputs/model_comparison.csv")


print("\nFeature Engineering:")
print("1. TenureGroup groups employees based on years at the company.")
print("2. CareerOutsideYears calculates working years outside the company.")
print("3. IncomePerJobLevel calculates income according to job level.")
print("4. PromotionGapRatio measures promotion time relative to company tenure.")
print("5. OverTimeFlag converts overtime into numerical values.")


print("\nConclusion:")
print("Logistic Regression is used as the baseline model.")
print("Random Forest is used to compare performance.")
print("ROC-AUC measures the ability to distinguish between classes.")
print("F1-score balances precision and recall.")
print("Five-fold cross-validation provides a reliable model comparison.")
print("The test dataset is kept separate for final evaluation.")
