import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load the trained model and preprocessing objects and data
df = pd.read_csv("HR_job_accept_feature_engineering.csv")
model = joblib.load("best_model.pkl")
preprocessing = joblib.load("preprocessing.pkl")

# Set up the Streamlit app

st.set_page_config(page_title="HR_Job_Acceptance_Prediction", page_icon=":bar_chart:", layout="wide")
st.title("HR Job Acceptance Prediction")
st.write("Predicting whether a candidate will be placed.")

# Sidebar filters
st.sidebar.header("Filters")
tiers = st.sidebar.multiselect("Company tier", sorted(df["company_tier"].unique()),
                               default=sorted(df["company_tier"].unique()))
comps = st.sidebar.multiselect("Competition level", sorted(df["competition_level"].unique()),
                               default=sorted(df["competition_level"].unique()))
exps = st.sidebar.multiselect("Experience group", sorted(df["experience_group"].unique()),
                              default=sorted(df["experience_group"].unique()))

df = df[df["company_tier"].isin(tiers)
        & df["competition_level"].isin(comps)
        & df["experience_group"].isin(exps)].copy()

if df.empty:
    st.warning("No candidates match the selected filters.")
    st.stop()

#metrics 
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Candidates", f"{len(df):,}")
col2.metric("Placement Rate (%)", f"{df['placed'].mean() * 100:.1f}%")
col3.metric("Job Acceptance Rate (%)", f"{df['placed'].mean() * 100:.1f}%")
col4.metric("Offer Dropout Rate (%)", f"{(1 - df['placed'].mean()) * 100:.1f}%")

col5, col6 = st.columns(2)
col5.metric("Average Interview Score", f"{df['interview_score'].mean():.1f}")
col6.metric("Average Skills Match %", f"{df['skills_match_percentage'].mean():.1f}")



# DATA VISUALIZATION

st.header("📊 EDA & ML Analytics")

# Prepare target labels
# Assumes placed: 1 = Placed, 0 = Not Placed
df["status"] = df["placed"].map({
    1: "Placed",
    0: "Not Placed"
})

# Calculate interview score if it does not already exist
if "interview_score" not in df.columns:
    df["interview_score"] = df[
        ["technical_score", "aptitude_score", "communication_score"]
    ].mean(axis=1)

# Create academic score from the available academic columns
if "Academic_scores" not in df.columns:
    df["Academic_scores"] = df[
        ["ssc_percentage", "hsc_percentage", "degree_percentage"]
    ].mean(axis=1)

# Calculate academic bands
df["Academic_band"] = pd.cut(
    df["Academic_scores"],
    bins=[0, 60, 70, 80, 100],
    labels=["below_60", "60-70", "70-80", "80-100"],
    include_lowest=True
)

placement_rate = (
    df.groupby("Academic_band", observed=False)["placed"].mean() * 100
)

# Calculate skills bands
df["skills_band"] = pd.cut(
    df["skills_match_percentage"],
    bins=[0, 60, 70, 80, 90, 100],
    labels=["Below 60", "60-70", "70-80", "80-90", "90-100"],
    include_lowest=True
)

# Calculate certification groups
df["cert_group"] = (
    df["certifications_count"]
    .clip(upper=4)
    .astype(int)
    .astype(str)
    .replace("4", "4+")
)

# Calculate interview performance bands
df["interview_band"] = pd.cut(
    df["interview_score"],
    bins=[0, 60, 70, 100],
    labels=["Poor", "Average", "Good"],
    include_lowest=True
)


col1, col2 = st.columns(2)

with col1:
    st.subheader(" Placement Rate vs Academic Scores")

    fig, ax = plt.subplots(figsize=(5, 3))
    placement_rate.plot(kind="bar", ax=ax)

    ax.set_xlabel("Academic Band")
    ax.set_ylabel("Placement Rate (%)")
    ax.tick_params(axis="x", rotation=0)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with col2:
    st.subheader("Skills Match vs Interview Score")

    fig, ax = plt.subplots(figsize=(5, 3))

    sns.boxplot(
        data=df,
        x="skills_band",
        y="interview_score",
        ax=ax
    )

    ax.set_xlabel("Skills Band")
    ax.set_ylabel("Interview Score")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


col1, col2 = st.columns(2)

with col1:
    st.subheader("Placed and Not Placed by Certifications")

    fig, ax = plt.subplots(figsize=(5, 3))

    sns.countplot(
        data=df,
        x="cert_group",
        hue="status",
        order=["0", "1", "2", "3", "4+"],
        ax=ax
    )

    ax.set_xlabel("Number of Certifications")
    ax.set_ylabel("Candidate Count")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with col2:
    st.subheader(" Acceptance Rate by Company Tier")

    tier_rate = (
        df.groupby("company_tier")["placed"].mean() * 100
    )

    fig, ax = plt.subplots(figsize=(5, 3))
    tier_rate.plot(kind="bar", ax=ax)

    ax.set_xlabel("Company Tier")
    ax.set_ylabel("Acceptance Rate (%)")
    ax.tick_params(axis="x", rotation=0)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


col1, col2 = st.columns(2)

with col1:
    st.subheader("Placement Rate by Years of Experience")

    experience_rate = (
        df.groupby("years_of_experience")["placed"].mean() * 100
    )

    fig, ax = plt.subplots(figsize=(5, 3))
    experience_rate.plot(kind="line", marker="o", ax=ax)

    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Placement Rate (%)")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with col2:
    st.subheader("Placement Rate by Interview Performance")

    interview_rate = (
        df.groupby("interview_band", observed=False)["placed"].mean() * 100
    )

    fig, ax = plt.subplots(figsize=(5, 3))
    interview_rate.plot(kind="bar", ax=ax)

    ax.set_xlabel("Interview Performance")
    ax.set_ylabel("Placement Rate (%)")
    ax.tick_params(axis="x", rotation=0)

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    col1, col2 = st.columns(2)




#create input fields for user to enter candidate information
st.subheader("Candidate Information")

age_years = st.number_input("Age", min_value=21, max_value=34, value=25,help ="Enter the candidate's age between 21 and 34 years.")
gender = st.selectbox("Gender", options=["Male", "Female"])


ssc_percentage = st.number_input(
    "SSC Percentage", min_value=50.0, max_value=95.0, value=75.0, help="Enter the candidate's SSC percentage between 50% and 95%."
)

hsc_percentage = st.number_input(
    "HSC Percentage", min_value=50.0, max_value=95.0, value=75.0, help="Enter the candidate's HSC percentage between 50% and 95%."
)

degree_percentage = st.number_input(
    "Degree Percentage", min_value=55.0, max_value=95.0, value=75.0, help="Enter the candidate's degree percentage between 55% and 95%."
)

degree_specialization = st.selectbox(
    "Degree Specialization",
    ["Computer Science", "Information Technology",
     "Electronics", "Mechanical", "Others"]
)

technical_score = st.number_input(
    "Technical Score", min_value=40.0, max_value=100.0, value=70.0, help="Enter the candidate's technical score between 40 and 100."
)

aptitude_score = st.number_input(
    "Aptitude Score", min_value=40.0, max_value=100.0, value=70.0, help="Enter the candidate's aptitude score between 40 and 100."
)

communication_score = st.number_input(
    "Communication Score", min_value=45.0, max_value=100.0, value=70.0, help="Enter the candidate's communication score between 45 and 100."
)

skills_match_percentage = st.number_input(
    "Skills Match Percentage",
    min_value=45.0, max_value=100.0, value=75.0, help="Enter the candidate's skills match percentage between 45% and 100%."
)

certifications_count = st.number_input(
    "Number of Certifications", min_value=0, max_value=8, value=1, help="Enter the number of certifications between 0 and 8."
)

internship_experience = st.selectbox(
    "Internship Experience", ["Yes", "No"], help="Select whether the candidate has internship experience."  
)

years_of_experience = st.number_input(
    "Years of Experience", min_value=0, max_value=5, value=1, help="Enter the number of years of experience between 0 and 5."
)

career_switch_willingness = st.selectbox(
    "Career Switch Willingness", ["Willing", "Not Willing"], help="Select whether the candidate is willing to switch careers."
)

relevant_experience = st.selectbox(
    "Relevant Experience", ["Relevant", "Not Relevant"], help="Select whether the candidate has relevant experience."
)

previous_ctc_lpa = st.number_input(
    "Previous CTC (LPA)", min_value=1.0, max_value=14.0, value=3.0, help="Enter the candidate's previous CTC in LPA between 1.0 and 14.0."
)

expected_ctc_lpa = st.number_input(
    "Expected CTC (LPA)", min_value=3.0, max_value=15.0, value=5.0, help="Enter the candidate's expected CTC in LPA between 3.0 and 15.0."
)

company_tier = st.selectbox(
    "Company Tier", ["Tier 1", "Tier 2", "Tier 3"], help="Select the tier of the company."
)

job_role_match = st.selectbox(
    "Job Role Match", ["Matched", "Not Matched"], help="Select whether the candidate's role matches the job description."
)

competition_level = st.selectbox(
    "Competition Level", ["Low", "Medium", "High"], help="Select the competition level."
)

bond_requirement = st.selectbox(
    "Bond Requirement", ["Required", "Not Required"], help="Select whether a bond is required."
)

notice_period_days = st.number_input(
    "Notice Period (Days)", min_value=0, max_value=90, value=0, help="Enter the notice period in days between 0 and 90."
)

layoff_history = st.selectbox("Layoff History", ["Yes", "No"], help="Select whether the candidate has a layoff history.")

employment_gap_months = st.number_input(
    "Employment Gap (Months)", min_value=0, max_value=18, value=0, help="Enter the employment gap in months between 0 and 18."
)

relocation_willingness = st.selectbox(
    "Relocation Willingness", ["Willing", "Not Willing"], help="Select whether the candidate is willing to relocate."
)

# Predict
if st.button("Predict Job Outcome"):

    input_data = pd.DataFrame([{
        "age_years": age_years,
        "gender": gender,
        "ssc_percentage": ssc_percentage,
        "hsc_percentage": hsc_percentage,
        "degree_percentage": degree_percentage,
        "degree_specialization": degree_specialization,
        "technical_score": technical_score,
        "aptitude_score": aptitude_score,
        "communication_score": communication_score,
        "skills_match_percentage": skills_match_percentage,
        "certifications_count": certifications_count,
        "internship_experience": internship_experience,
        "years_of_experience": years_of_experience,
        "career_switch_willingness": career_switch_willingness,
        "relevant_experience": relevant_experience,
        "previous_ctc_lpa": previous_ctc_lpa,
        "expected_ctc_lpa": expected_ctc_lpa,
        "company_tier": company_tier,
        "job_role_match": job_role_match,
        "competition_level": competition_level,
        "bond_requirement": bond_requirement,
        "notice_period_days": notice_period_days,
        "layoff_history": layoff_history,
        "employment_gap_months": employment_gap_months,
        "relocation_willingness": relocation_willingness
    }])

    # 1. Derived features (same rules as the notebook)
    input_data["interview_score"] = input_data[
        ["technical_score", "aptitude_score", "communication_score"]
    ].mean(axis=1)

    input_data["experience_group"] = pd.cut(
        input_data["years_of_experience"], [-np.inf, 0, 3, np.inf],
        labels=["fresher", "junior", "senior"]
    ).astype(str)

    input_data["skills_level"] = pd.cut(
        input_data["skills_match_percentage"], [-np.inf, 60, 80, np.inf],
        labels=["low", "medium", "high"]
    ).astype(str)

    input_data["performance"] = pd.cut(
        input_data["interview_score"], [-np.inf, 60.05, 76.53, np.inf],
        labels=["poor", "good", "excellent"]
    ).astype(str)

    # 2. Label encoding
    for col in preprocessing["label_cols"]:
        input_data[col] = preprocessing["label_encoders"][col].transform(
            input_data[col]
        )

    # 3. One-hot encoding
    ohe_col = preprocessing["ohe_col"]
    ohe_values = preprocessing["ohe"].transform(input_data[[ohe_col]])

    ohe_df = pd.DataFrame(
        ohe_values,
        columns=preprocessing["ohe"].get_feature_names_out([ohe_col]),
        index=input_data.index
    )

    input_data = pd.concat(
        [input_data.drop(columns=[ohe_col]), ohe_df],
        axis=1
    )

    # 4. Ordinal encoding
    input_data[preprocessing["ord_cols"]] = preprocessing["ordinal"].transform(
        input_data[preprocessing["ord_cols"]]
    )

    # 5. Scaling
    input_data[preprocessing["num_cols"]] = preprocessing["scaler"].transform(
        input_data[preprocessing["num_cols"]]
    )

    # 6. Same columns and order as training
    preprocess = input_data[preprocessing["feature_columns"]]

    # 7. Predict
    prediction = model.predict(preprocess)[0]

    classes = list(model.classes_)
    probability = model.predict_proba(preprocess)[0][classes.index("Placed")]

    st.subheader("Prediction Result")

    if prediction == 1 or prediction == "Placed":
        st.success("Predicted outcome: Placed")
    else:
        st.warning("Predicted outcome: Not Placed")

    st.metric("Estimated Placement Probability", f"{probability:.1%}")