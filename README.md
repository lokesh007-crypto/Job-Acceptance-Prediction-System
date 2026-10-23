# Job Acceptance Prediction System

### Machine Learning | HR Analytics | Python | Streamlit

## About the Project

Getting selected for a job depends on several factors, including technical skills, experience, interview performance, and how well a candidate matches the job requirements.

In this project, I built a **Job Acceptance Prediction System** using machine learning to predict whether a candidate is likely to be **Placed or Not Placed**.

My goal was not just to build a prediction model, but also to understand which factors influence placement outcomes and present those findings through an interactive dashboard.

## Dataset Overview

I worked with an HR placement dataset containing:

- **51,500 candidate records**
- **26 columns** covering education, skills, experience, interview scores, salary expectations, and job-related information
- **49,972 records** remaining after data cleaning

The target variable is `status`, which represents whether a candidate was Placed or Not Placed.

## Data Cleaning and Preprocessing

Before building the models, I cleaned and prepared the dataset to improve data quality.

The main steps included:

- Removed 1,500 duplicate records.
- Standardized inconsistent categorical values such as "Male" and "male".
- Handled missing values using mean, median, and mode imputation.
- Identified outliers using the IQR method and boxplots.
- Checked data consistency and invalid values.
- Applied Label Encoding, One-Hot Encoding, and Ordinal Encoding.
- Used StandardScaler for numerical features.

I also created additional features such as experience groups, skills levels, and interview performance categories to support the analysis.

## Exploratory Data Analysis (EDA)

I explored the dataset to understand how different factors relate to placement success.

### Key Findings

**Factors associated with higher placement rates:**
- Higher technical assessment scores
- More years of work experience
- Better skills match with job requirements
- Relevant job role match
- Internship experience

**Factors associated with lower placement rates:**
- Job role mismatch
- Previous layoff history
- Mandatory service bonds
- Higher salary expectations
- High competition for a position

**Factors with little or no noticeable relationship:**
- Academic percentages
- Number of certifications
- Company tier
- Candidate age

One interesting finding was that technical skills and relevant experience showed a much stronger relationship with placement outcomes than academic marks or certifications.

These findings are based on patterns observed in the dataset and do not necessarily establish cause and effect.

## Machine Learning Models

After completing data preprocessing and feature engineering, I trained and evaluated four classification algorithms:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

I compared their performance using Accuracy, Precision, Recall, F1 Score, and ROC-AUC.

### Model Performance

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 87.2% | 0.779 | 0.941 |
| Decision Tree | 83.6% | 0.726 | 0.913 |
| Random Forest | 88.3% | 0.793 | 0.954 |
| **Gradient Boosting** | **89.7%** | **0.821** | **0.964** |

**Gradient Boosting performed the best** among the four models, achieving 89.7% test accuracy and an ROC-AUC of 0.964.

It also maintained similar training and testing accuracy, indicating good generalization on the held-out test dataset.

## Streamlit Application

To make the project more practical, I developed an interactive web application using Streamlit.

The application has two main sections.

### 1. HR Analytics Dashboard

The dashboard helps users explore placement trends through interactive charts and key performance indicators.

It includes:
- Total candidates and placement rate
- Job acceptance and offer dropout indicators
- Average interview scores
- Skills match analysis
- Placement trends based on experience
- Filters for company tier, competition level, and experience group

### 2. Job Acceptance Prediction

Users can enter a candidate's details, including technical scores, experience, skills match, and job-related information.

The trained model then provides:
- **Predicted outcome:** Placed or Not Placed
- **Placement probability:** The model's estimated probability of placement

This makes it easier to explore how different candidate profiles may influence the predicted outcome.

## Technologies Used

| Category | Tools |
|---|---|
| Programming | Python |
| Data Analysis | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | scikit-learn |
| Web Application | Streamlit |
| Model Saving | joblib |

## What I Learned

Working on this project helped me gain practical experience in the complete machine learning workflow, from understanding raw data to building a working prediction application.

I improved my skills in:

- Cleaning and preparing real-world datasets
- Performing exploratory data analysis
- Feature engineering and categorical encoding
- Training and comparing classification models
- Evaluating models using multiple performance metrics
- Understanding overfitting and model generalization
- Saving trained models and integrating them into Streamlit

One of my biggest takeaways was that **building a good machine learning model is not just about achieving high accuracy. Understanding the data, selecting meaningful features, and evaluating the model properly are equally important.**

## Future Improvements

I plan to improve this project further by:

- Applying hyperparameter tuning and cross-validation
- Building a complete scikit-learn preprocessing pipeline
- Adding SHAP explanations for model predictions
- Supporting batch predictions through CSV uploads
- Integrating MySQL for data storage and querying

##Conclusion

This project gave me hands-on experience in data analysis, machine learning, and application development.

It helped me understand how candidate information can be analyzed to identify placement trends and how machine learning can support recruitment-related decisions.

The prediction system is intended as an analytical tool, not as a replacement for human recruitment decisions.

---

**Thank you for checking out my project!**

Feel free to explore the code and share your feedback.
