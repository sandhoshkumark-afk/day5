
import pandas as pd
import joblib
import argparse
import os


def create_features(data):

    data = data.copy()

    data["TenureGroup"] = pd.cut(
        data["YearsAtCompany"],
        bins=[-1, 2, 5, 10, float("inf")],
        labels=[
            "New",
            "Medium",
            "Experienced",
            "Senior"
        ]
    )

    data["CareerOutsideYears"] = (
        data["TotalWorkingYears"]
        - data["YearsAtCompany"]
    )

    data["IncomePerJobLevel"] = (
        data["MonthlyIncome"] / data["JobLevel"]
    )

    data["PromotionGapRatio"] = (
        data["YearsSinceLastPromotion"]
        / (data["YearsAtCompany"] + 1)
    )

    data["OverTimeFlag"] = (
        data["OverTime"].map({
            "Yes": 1,
            "No": 0
        })
    )

    data = data.drop(
        columns=["EmployeeNumber"],
        errors="ignore"
    )

    return data



def predict_employees(input_file, output_file):

    # Load saved model
    model_path = "models/customer_attrition_model.joblib"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Saved model not found: " + model_path
        )

    model_bundle = joblib.load(model_path)

    model = model_bundle["model"]
    threshold = model_bundle["threshold"]

    print("Model loaded:", model_bundle["model_name"])
    print("Threshold:", round(threshold, 4))

    new_data = pd.read_csv(input_file)

    if new_data.empty:
        raise ValueError("Input CSV contains no employee records.")

    required_columns = [
        "YearsAtCompany",
        "TotalWorkingYears",
        "MonthlyIncome",
        "JobLevel",
        "YearsSinceLastPromotion",
        "OverTime"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in new_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    X_new = create_features(new_data)

    probabilities = model.predict_proba(X_new)[:, 1]

   
    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = new_data.copy()

    results["Attrition_Prediction"] = [
        "Yes" if value == 1 else "No"
        for value in predictions
    ]

    results["Attrition_Probability"] = probabilities

    # Save predictions
    results.to_csv(
        output_file,
        index=False
    )

    print("\nPredictions generated successfully!")

    print("Total employees:", len(results))

    print(
        "Predicted attrition:",
        int(predictions.sum())
    )

    print(
        "Predicted retention:",
        int((predictions == 0).sum())
    )

    print("Output saved:", output_file)

    print("\nPrediction results:")
    print(
        results[
            [
                "Attrition_Prediction",
                "Attrition_Probability"
            ]
        ]
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="IBM HR Employee Attrition Prediction"
    )

    parser.add_argument(
        "--input",
        default="data/new_employees.csv"
    )

    parser.add_argument(
        "--output",
        default="predictions.csv"
    )

    args = parser.parse_args()

    predict_employees(
        args.input,
        args.output
    )
