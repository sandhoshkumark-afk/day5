Final Project Report
IBM HR Employee Attrition Prediction
1. Problem Statement

The objective of this project is to develop a machine learning model that predicts employee attrition. The model helps organizations identify employees who may leave and supports HR departments in developing employee retention strategies.

2. Dataset

The IBM HR Employee Attrition dataset was used.

The dataset contains employee information, including:

Age and gender
Job role and job level
Monthly income
Years of experience
Job satisfaction
Overtime
Work-life balance

The dataset was divided into 80% training data and 20% held-out testing data using stratified sampling.

3. Methodology

Three machine learning algorithms were implemented:

Logistic Regression
Random Forest
XGBoost

Feature engineering was performed to create five additional features:

TenureGroup
CareerOutsideYears
IncomePerJobLevel
PromotionGapRatio
OverTimeFlag

A ColumnTransformer and Pipeline were used for preprocessing. Class imbalance was addressed using class weights and scale_pos_weight.

RandomizedSearchCV was used to tune the best two models using ROC-AUC scoring.

The best-performing model was selected using cross-validation. A classification threshold was chosen to target at least 75% recall.

4. Results

Selected Model: [Enter actual model name]

Evaluation Metric	Result
ROC-AUC	[Actual value]
F1-score	[Actual value]
Precision	[Actual value]
Recall	[Actual value]
Threshold	[Actual value]

Confusion Matrix

[Insert your actual confusion matrix]

The selected model was saved using Joblib. A prediction script was developed to generate attrition predictions and probabilities for new employee records.

5. Limitations
The dataset may not represent every organization.
Employee behaviour and workplace conditions can change.
Model predictions are estimates, not guarantees.
Historical data may contain bias.
Sample input records do not represent genuinely new employees.
6. Recommendations
Identify employees with high predicted attrition probabilities.
Improve employee engagement and satisfaction.
Review overtime and work-life balance.
Provide career development opportunities.
Monitor model performance regularly.
Use predictions as decision-support information rather than making automatic employment decisions.
Conclusion

This project demonstrates an end-to-end employee attrition prediction workflow, including data preprocessing, feature engineering, model comparison, hyperparameter tuning, final evaluation, model saving and prediction generation.