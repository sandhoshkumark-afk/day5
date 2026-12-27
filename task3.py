
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    RandomizedSearchCV,
    cross_val_predict
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
    roc_curve,
    classification_report,
    confusion_matrix,
    precision_recall_curve
)

warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
)

X = df.drop("Attrition", axis=1)
y = df["Attrition"].map({"No": 0, "Yes": 1})

# Split data immediately
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Feature engineering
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

    data = data.drop(
        columns=["EmployeeNumber"],
        errors="ignore"
    )

    return data


X_train = create_features(X_train)
X_test = create_features(X_test)


# Identify numerical and categorical columns
numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()


# Preprocessing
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


# Handle class imbalance
scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)


# Define three models
models = {
    "Logistic Regression": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=1
        ))
    ]),

    "XGBoost": Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        ))
    ])
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Initial comparison of three models
print("\nInitial Model Comparison")

initial_results = []

for name, model in models.items():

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

    initial_results.append({
        "Model": name,
        "CV ROC-AUC": scores["test_roc_auc"].mean(),
        "CV F1": scores["test_f1"].mean()
    })

initial_df = pd.DataFrame(initial_results)

print(initial_df.round(4).to_string(index=False))


# Select the best two models using ROC-AUC
best_two = (
    initial_df.sort_values(
        "CV ROC-AUC",
        ascending=False
    )["Model"].head(2).tolist()
)

print("\nModels selected for tuning:")
print(best_two)


# Hyperparameter search spaces
parameter_grids = {
    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1, 5, 10, 20],
        "classifier__solver": ["liblinear", "lbfgs"]
    },

    "Random Forest": {
        "classifier__n_estimators": [100, 150, 200, 300],
        "classifier__max_depth": [5, 10, 15, 20, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4, 6]
    },

    "XGBoost": {
        "classifier__n_estimators": [100, 150, 200, 300],
        "classifier__max_depth": [2, 3, 4, 5, 6],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0]
    }
}


# Tune the best two models
final_models = {}
tuning_results = []

for name in best_two:

    print("\nTuning:", name)

    search = RandomizedSearchCV(
        estimator=models[name],
        param_distributions=parameter_grids[name],
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True
    )

    start_time = time.time()

    search.fit(X_train, y_train)

    elapsed_time = time.time() - start_time

    final_models[name] = search.best_estimator_

    tuning_results.append({
        "Model": name,
        "Best ROC-AUC": search.best_score_,
        "Best Parameters": str(search.best_params_),
        "Time (seconds)": round(elapsed_time, 2)
    })

    print("Best Parameters:")
    print(search.best_params_)

    print("Best ROC-AUC:", round(search.best_score_, 4))
    print("Time:", round(elapsed_time, 2), "seconds")


# Keep the third model with its baseline settings
for name in models:

    if name not in final_models:
        final_models[name] = models[name]


# Cross-validation comparison after tuning
print("\nFinal Cross-Validation Results")

results = []

for name, model in final_models.items():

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

    results.append({
        "Model": name,
        "CV ROC-AUC": scores["test_roc_auc"].mean(),
        "CV F1": scores["test_f1"].mean()
    })


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "CV ROC-AUC",
    ascending=False
)

print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)


# Fit the final models and get test probabilities
test_probabilities = {}

for name, model in final_models.items():

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    test_probabilities[name] = probabilities


# ROC curve for all three models
plt.figure(figsize=(9, 6))

for name, probabilities in test_probabilities.items():

    auc = roc_auc_score(y_test, probabilities)

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/roc_curve_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


# Choose the best model using CV ROC-AUC
best_model_name = results_df.iloc[0]["Model"]
best_model = final_models[best_model_name]

print("\nBest Model:", best_model_name)


# Select threshold using out-of-fold training probabilities
oof_probabilities = cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]


precision_values, recall_values, thresholds = precision_recall_curve(
    y_train,
    oof_probabilities
)

valid_indices = np.where(
    recall_values[:-1] >= 0.75
)[0]

if len(valid_indices) > 0:

    best_index = valid_indices[
        np.argmax(precision_values[valid_indices])
    ]

    chosen_threshold = thresholds[best_index]

else:
    chosen_threshold = 0.5


print("\nSelected Threshold:", round(chosen_threshold, 4))


# Final test evaluation using selected threshold
best_test_probabilities = test_probabilities[best_model_name]

y_test_pred = (
    best_test_probabilities >= chosen_threshold
).astype(int)

print("\nFinal Test Results")

print("ROC-AUC:", round(
    roc_auc_score(y_test, best_test_probabilities), 4
))

print("Precision:", round(
    precision_score(y_test, y_test_pred, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, y_test_pred, zero_division=0), 4
))

print("F1 Score:", round(
    f1_score(y_test, y_test_pred, zero_division=0), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))


# Feature importance
fitted_preprocessor = best_model.named_steps["preprocessor"]
fitted_classifier = best_model.named_steps["classifier"]

feature_names = fitted_preprocessor.get_feature_names_out()

if hasattr(fitted_classifier, "feature_importances_"):

    importances = fitted_classifier.feature_importances_

elif hasattr(fitted_classifier, "coef_"):

    importances = np.abs(
        fitted_classifier.coef_[0]
    )

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print("\nTop 5 Important Features:")
print(importance_df.head(5).to_string(index=False))


# Feature importance chart
top_features = importance_df.head(15).sort_values(
    "Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature",
    hue="Feature",
    palette="viridis",
    legend=False
)

plt.title(f"Top 15 Feature Importances - {best_model_name}")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig(
    "outputs/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()


importance_df.to_csv(
    "outputs/feature_importance.csv",
    index=False
)


# Business explanation
business_explanations = {
    "OverTime": "Overtime may indicate heavy workload and work-life balance problems.",
    "MonthlyIncome": "Income may influence employee satisfaction and retention.",
    "JobLevel": "Job level reflects seniority and career progression.",
    "YearsAtCompany": "Employee tenure can indicate loyalty and retention.",
    "YearsInCurrentRole": "Time in the current role may reflect career growth opportunities.",
    "JobSatisfaction": "Low job satisfaction may increase the likelihood of employees leaving.",
    "EnvironmentSatisfaction": "Workplace environment can influence employee satisfaction.",
    "WorkLifeBalance": "Poor work-life balance may contribute to employee turnover.",
    "DistanceFromHome": "Long commuting distances may affect employee retention.",
    "YearsSinceLastPromotion": "Long promotion gaps may indicate limited career progression.",
    "IncomePerJobLevel": "Income relative to job level may indicate perceived compensation fairness.",
    "TenureGroup": "Employee tenure group helps identify retention patterns at different career stages.",
    "CareerOutsideYears": "Previous work experience may reflect career stage and external experience.",
    "PromotionGapRatio": "Promotion time relative to tenure may indicate career progression delays.",
    "OverTimeFlag": "This feature identifies employees who work overtime."
}

print("\nBusiness Explanation of Top 5 Features:")

for _, row in importance_df.head(5).iterrows():

    feature = row["Feature"].split("__")[-1]

    explanation = business_explanations.get(
        feature,
        "This feature may help identify employee characteristics associated with attrition."
    )

    print(f"\n{feature}: {explanation}")


