Job Acceptance Prediction System
What this project does

Companies send out many job offers, but not every candidate ends up placed. This project predicts whether a candidate will be Placed or Not Placed. It also shows which factors matter most.

The data
About 51,500 candidate records
26 columns, including skills, experience, test scores and job details
Cleaned down to 49,972 records
How I cleaned it
Removed 1,500 duplicate rows
Fixed labels that were written in different ways, like “Male” and “male”
Filled in missing values instead of deleting rows
Checked for outliers and impossible values
What I found

Helps a candidate get placed:

A high technical score
More years of experience
A good skills match
A job role that fits the candidate
No layoff history

Makes it harder:

A job role that doesn’t fit
A layoff history
A required bond
A high salary expectation
Heavy competition

Doesn’t seem to matter:

College marks
Certifications
Company tier
Age
The models

I tried four models and compared them:

Logistic Regression
Decision Tree
Random Forest
Gradient Boosting (the best one)

Gradient Boosting scored:

89.7% accuracy
0.82 F1 score
0.96 ROC-AUC
The app

I built a simple Streamlit app with two parts:

A dashboard with charts you can filter by company tier, competition level and experience
A prediction form where you enter a candidate’s details and see the predicted result and the chance of placement

Built with

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit, joblib

Thank you.
