import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# 1. LOAD DATA AND MODEL
# =====================================================

df = pd.read_csv("HR_job_accept_feature_engineering.csv")
model = joblib.load("best_model.pkl")
preprocessing = joblib.load("preprocessing.pkl")

st.set_page_config(
    page_title="HR Job Acceptance Prediction",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# 2. SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "dashboard"


# =====================================================
# 3. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,#f4f7fb,#eaf0f8);
    color: #172b4d;
}

.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}

h1 {
    color: #142d4e !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #17365d !important;
}

[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #dce7f5;
    box-shadow: 0 4px 15px rgba(30,64,120,.07);
}

[data-testid="stMetricValue"] {
    color: #2563eb !important;
    font-weight: 800;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#102a43,#173f65);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(90deg,#2563eb,#0ea5e9);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 12px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border-radius: 15px;
    border: 1px solid #dce7f5;
    padding: 10px;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. REUSABLE FUNCTIONS
# =====================================================

def show_chart(title, plot_function, insight):

    with st.container(border=True):

        st.subheader(title)

        fig, ax = plt.subplots(figsize=(6, 3.5))

        plot_function(ax)

        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)

        plt.close(fig)

        st.markdown("**💡 Key Insight**")

        st.info(insight)


def get_high_low(series, metric_name):

    series = series.dropna()

    if series.empty:
        return "Not enough data to identify a meaningful pattern."

    highest = series.idxmax()
    lowest = series.idxmin()

    if highest == lowest:
        return (
            f"{highest} has the available highest and lowest "
            f"{metric_name} of {series.max():.1f}%."
        )

    return (
        f"{highest} has the highest {metric_name} "
        f"({series.max():.1f}%), while {lowest} has "
        f"the lowest ({series.min():.1f}%)."
    )


def percentage_insight(series, name):

    series = series.dropna()

    if series.empty:
        return "Not enough data to generate an insight."

    highest = series.idxmax()
    lowest = series.idxmin()

    if highest == lowest:
        return (
            f"{highest} shows the available highest and lowest "
            f"placement rate at {series.max():.1f}%."
        )

    return (
        f"Candidates in {highest} have the highest placement rate "
        f"at {series.max():.1f}%. The lowest placement rate is in "
        f"{lowest} at {series.min():.1f}%. "
        f"This shows differences in placement outcomes across {name}."
    )


# =====================================================
# 5. PAGE 1 - HR ANALYTICS DASHBOARD
# =====================================================

if st.session_state.page == "dashboard":

    st.title("📊 HR Job Acceptance Prediction")

    st.caption(
        "Predicting whether a candidate will be placed."
    )

    # -------------------------------------------------
    # SIDEBAR FILTERS
    # -------------------------------------------------

    st.sidebar.header("⚙️ Dashboard Filters")

    tiers = st.sidebar.multiselect(
        "Company Tier",
        sorted(df["company_tier"].dropna().unique()),
        default=sorted(df["company_tier"].dropna().unique())
    )

    comps = st.sidebar.multiselect(
        "Competition Level",
        sorted(df["competition_level"].dropna().unique()),
        default=sorted(df["competition_level"].dropna().unique())
    )

    exps = st.sidebar.multiselect(
        "Experience Group",
        sorted(df["experience_group"].dropna().unique()),
        default=sorted(df["experience_group"].dropna().unique())
    )

    filtered = df[
        df["company_tier"].isin(tiers)
        & df["competition_level"].isin(comps)
        & df["experience_group"].isin(exps)
    ].copy()

    if filtered.empty:
        st.warning("No candidates match the selected filters.")
        st.stop()

    # -------------------------------------------------
    # FEATURE PREPARATION
    # -------------------------------------------------

    if "interview_score" not in filtered.columns:

        filtered["interview_score"] = filtered[
            [
                "technical_score",
                "aptitude_score",
                "communication_score"
            ]
        ].mean(axis=1)

    if "Academic_scores" not in filtered.columns:

        filtered["Academic_scores"] = filtered[
            [
                "ssc_percentage",
                "hsc_percentage",
                "degree_percentage"
            ]
        ].mean(axis=1)

    filtered["status"] = filtered["placed"].map({
        1: "Placed",
        0: "Not Placed"
    })

    # -------------------------------------------------
    # KPI METRICS
    # -------------------------------------------------

    st.header("📌 Key Performance Indicators")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("Total Candidates", f"{len(filtered):,}"),
        ("Placement Rate (%)", f"{filtered['placed'].mean()*100:.1f}%"),
        ("Job Acceptance Rate (%)", f"{filtered['placed'].mean()*100:.1f}%"),
        ("Offer Dropout Rate (%)", f"{(1-filtered['placed'].mean())*100:.1f}%")
    ]

    for col, (label, value) in zip([c1, c2, c3, c4], metrics):
        col.metric(label, value)

    c5, c6 = st.columns(2)

    c5.metric(
        "Average Interview Score",
        f"{filtered['interview_score'].mean():.1f}"
    )

    c6.metric(
        "Average Skills Match %",
        f"{filtered['skills_match_percentage'].mean():.1f}"
    )

    st.divider()

    # =================================================
    # 6. EDA FEATURE ENGINEERING
    # =================================================

    filtered["Academic_band"] = pd.cut(
        filtered["Academic_scores"],
        [0, 60, 70, 80, 100],
        labels=["below_60", "60-70", "70-80", "80-100"],
        include_lowest=True
    )

    filtered["skills_band"] = pd.cut(
        filtered["skills_match_percentage"],
        [0, 60, 70, 80, 90, 100],
        labels=["Below 60", "60-70", "70-80", "80-90", "90-100"],
        include_lowest=True
    )

    filtered["cert_group"] = (
        filtered["certifications_count"]
        .clip(upper=4)
        .astype(int)
        .astype(str)
        .replace("4", "4+")
    )

    filtered["interview_band"] = pd.cut(
        filtered["interview_score"],
        [0, 60, 70, 100],
        labels=["Poor", "Average", "Good"],
        include_lowest=True
    )

    # =================================================
    # 7. CALCULATE INSIGHTS
    # =================================================

    # Insight 1: Academic placement rate

    academic_rate = (
        filtered.groupby(
            "Academic_band",
            observed=False
        )["placed"].mean() * 100
    )

    academic_insight = percentage_insight(
        academic_rate,
        "academic performance"
    )

    # Insight 2: Skills match vs interview score

    skills_median = filtered.groupby(
        "skills_band",
        observed=False
    )["interview_score"].median().dropna()

    if not skills_median.empty:

        best_skills = skills_median.idxmax()
        worst_skills = skills_median.idxmin()

        skills_insight = (
            f"The {best_skills} skills-match group has the highest "
            f"median interview score ({skills_median.max():.1f}). "
            f"The {worst_skills} group has the lowest median "
            f"({skills_median.min():.1f}). "
            "This helps understand how skills alignment relates "
            "to interview performance."
        )

    else:
        skills_insight = "Not enough data to compare skills groups."

    # Insight 3: Certifications

    cert_pivot = pd.crosstab(
        filtered["cert_group"],
        filtered["status"]
    ).reindex(
        ["0", "1", "2", "3", "4+"],
        fill_value=0
    )

    placed_counts = cert_pivot.get(
        "Placed",
        pd.Series(0, index=cert_pivot.index)
    )

    not_placed_counts = cert_pivot.get(
        "Not Placed",
        pd.Series(0, index=cert_pivot.index)
    )

    cert_insight = (
        f"The {placed_counts.idxmax()} certification group has "
        f"the highest number of placed candidates "
        f"({placed_counts.max()}). "
        f"The {not_placed_counts.idxmax()} certification group "
        f"has the highest number of not-placed candidates "
        f"({not_placed_counts.max()}). "
        "These are candidate counts, not placement percentages."
    )

    # Insight 4: Company tier

    tier_rate = (
        filtered.groupby("company_tier")["placed"].mean() * 100
    )

    tier_insight = percentage_insight(
        tier_rate,
        "company tier"
    )

    # Insight 5: Experience

    experience_rate = (
        filtered.groupby("years_of_experience")["placed"].mean() * 100
    )

    experience_insight = percentage_insight(
        experience_rate,
        "years of experience"
    )

    # Insight 6: Interview performance

    interview_rate = (
        filtered.groupby(
            "interview_band",
            observed=False
        )["placed"].mean() * 100
    )

    interview_insight = percentage_insight(
        interview_rate,
        "interview performance"
    )

    # =================================================
    # 8. EDA VISUALIZATIONS WITH INSIGHTS
    # =================================================

    st.header("📊 EDA & ML Analytics")

    # -------------------------------------------------
    # CHART 1 & 2
    # -------------------------------------------------

    c1, c2 = st.columns(2)

    with c1:

        show_chart(
            "📈 Placement Rate vs Academic Scores",

            lambda ax: (
                academic_rate.plot(kind="bar", ax=ax),
                ax.set_xlabel("Academic Band"),
                ax.set_ylabel("Placement Rate (%)"),
                ax.tick_params(axis="x", rotation=0)
            ),

            academic_insight
        )

    with c2:

        show_chart(
            "🎯 Skills Match vs Interview Score",

            lambda ax: (
                sns.boxplot(
                    data=filtered,
                    x="skills_band",
                    y="interview_score",
                    ax=ax
                ),
                ax.set_xlabel("Skills Band"),
                ax.set_ylabel("Interview Score")
            ),

            skills_insight
        )

    # -------------------------------------------------
    # CHART 3 & 4
    # -------------------------------------------------

    c1, c2 = st.columns(2)

    with c1:

        def certification_chart(ax):

            sns.countplot(
                data=filtered,
                x="cert_group",
                hue="status",
                order=["0", "1", "2", "3", "4+"],
                ax=ax
            )

            ax.set_xlabel("Number of Certifications")
            ax.set_ylabel("Candidate Count")

        show_chart(
            "🏆 Placed and Not Placed by Certifications",
            certification_chart,
            cert_insight
        )

    with c2:

        show_chart(
            "🏢 Acceptance Rate by Company Tier",

            lambda ax: (
                tier_rate.plot(kind="bar", ax=ax),
                ax.set_xlabel("Company Tier"),
                ax.set_ylabel("Acceptance Rate (%)"),
                ax.tick_params(axis="x", rotation=0)
            ),

            tier_insight
        )

    # -------------------------------------------------
    # CHART 5 & 6
    # -------------------------------------------------

    c1, c2 = st.columns(2)

    with c1:

        show_chart(
            "💼 Placement Rate by Years of Experience",

            lambda ax: (
                experience_rate.plot(
                    kind="line",
                    marker="o",
                    ax=ax
                ),
                ax.set_xlabel("Years of Experience"),
                ax.set_ylabel("Placement Rate (%)")
            ),

            experience_insight
        )

    with c2:

        show_chart(
            "⭐ Placement Rate by Interview Performance",

            lambda ax: (
                interview_rate.plot(kind="bar", ax=ax),
                ax.set_xlabel("Interview Performance"),
                ax.set_ylabel("Placement Rate (%)"),
                ax.tick_params(axis="x", rotation=0)
            ),

            interview_insight
        )

    # =================================================
    # 9. CANDIDATE INFORMATION
    # =================================================

    st.divider()

    st.header("🧑‍💼 Candidate Information")

    st.caption(
        "Enter candidate details to predict the job outcome."
    )

    # Field configuration

    fields = [

        ("age_years", "Age", "number", 21, 34, 25),

        ("gender", "Gender", "select", ["Male", "Female"]),

        ("ssc_percentage", "SSC Percentage", "number", 50.0, 95.0, 75.0),

        ("hsc_percentage", "HSC Percentage", "number", 50.0, 95.0, 75.0),

        ("degree_percentage", "Degree Percentage", "number", 55.0, 95.0, 75.0),

        ("degree_specialization", "Degree Specialization", "select",
         ["Computer Science", "Information Technology", "Electronics",
          "Mechanical", "Others"]),

        ("technical_score", "Technical Score", "number", 40.0, 100.0, 70.0),

        ("aptitude_score", "Aptitude Score", "number", 40.0, 100.0, 70.0),

        ("communication_score", "Communication Score", "number", 45.0, 100.0, 70.0),

        ("skills_match_percentage", "Skills Match Percentage", "number", 45.0, 100.0, 75.0),

        ("certifications_count", "Number of Certifications", "number", 0, 8, 1),

        ("internship_experience", "Internship Experience", "select", ["Yes", "No"]),

        ("years_of_experience", "Years of Experience", "number", 0, 5, 1),

        ("career_switch_willingness", "Career Switch Willingness", "select",
         ["Willing", "Not Willing"]),

        ("relevant_experience", "Relevant Experience", "select",
         ["Relevant", "Not Relevant"]),

        ("previous_ctc_lpa", "Previous CTC (LPA)", "number", 1.0, 14.0, 3.0),

        ("expected_ctc_lpa", "Expected CTC (LPA)", "number", 3.0, 15.0, 5.0),

        ("company_tier", "Company Tier", "select",
         ["Tier 1", "Tier 2", "Tier 3"]),

        ("job_role_match", "Job Role Match", "select",
         ["Matched", "Not Matched"]),

        ("competition_level", "Competition Level", "select",
         ["Low", "Medium", "High"]),

        ("bond_requirement", "Bond Requirement", "select",
         ["Required", "Not Required"]),

        ("notice_period_days", "Notice Period (Days)", "number", 0, 90, 0),

        ("layoff_history", "Layoff History", "select", ["Yes", "No"]),

        ("employment_gap_months", "Employment Gap (Months)", "number", 0, 18, 0),

        ("relocation_willingness", "Relocation Willingness", "select",
         ["Willing", "Not Willing"])
    ]

    input_data = {}

    with st.form("candidate_form"):

        columns = st.columns(3)

        for i, field in enumerate(fields):

            key, label, kind = field[:3]

            with columns[i % 3]:

                if kind == "number":

                    input_data[key] = st.number_input(
                        label,
                        min_value=field[3],
                        max_value=field[4],
                        value=field[5]
                    )

                else:

                    input_data[key] = st.selectbox(
                        label,
                        field[3]
                    )

        submitted = st.form_submit_button(
            "🚀 Predict Job Outcome",
            use_container_width=True
        )

    # =================================================
    # 10. ML PREDICTION
    # =================================================

    if submitted:

        try:

            X = pd.DataFrame([input_data])

            # Derived features

            X["interview_score"] = X[
                [
                    "technical_score",
                    "aptitude_score",
                    "communication_score"
                ]
            ].mean(axis=1)

            X["experience_group"] = pd.cut(
                X["years_of_experience"],
                [-np.inf, 0, 3, np.inf],
                labels=["fresher", "junior", "senior"]
            ).astype(str)

            X["skills_level"] = pd.cut(
                X["skills_match_percentage"],
                [-np.inf, 60, 80, np.inf],
                labels=["low", "medium", "high"]
            ).astype(str)

            X["performance"] = pd.cut(
                X["interview_score"],
                [-np.inf, 60, 80, np.inf],
                labels=["poor", "good", "excellent"]
            ).astype(str)

            # Label encoding

            for col in preprocessing["label_cols"]:

                X[col] = preprocessing["label_encoders"][col].transform(
                    X[col]
                )

            # One-hot encoding

            ohe_col = preprocessing["ohe_col"]

            ohe_values = preprocessing["ohe"].transform(
                X[[ohe_col]]
            )

            ohe_df = pd.DataFrame(
                ohe_values,
                columns=preprocessing["ohe"].get_feature_names_out(
                    [ohe_col]
                ),
                index=X.index
            )

            X = pd.concat(
                [X.drop(columns=[ohe_col]), ohe_df],
                axis=1
            )

            # Ordinal encoding

            X[preprocessing["ord_cols"]] = (
                preprocessing["ordinal"].transform(
                    X[preprocessing["ord_cols"]]
                )
            )

            # Scaling

            X[preprocessing["num_cols"]] = (
                preprocessing["scaler"].transform(
                    X[preprocessing["num_cols"]]
                )
            )

            # Feature column order

            X = X[preprocessing["feature_columns"]]

            # Model prediction

            prediction = model.predict(X)[0]

            classes = list(model.classes_)

            probability = model.predict_proba(X)[0][
                classes.index("Placed")
            ]

            # Save result

            st.session_state.prediction = (
                "Placed"
                if prediction == 1 or prediction == "Placed"
                else "Not Placed"
            )

            st.session_state.probability = probability

            # Navigate to result page

            st.session_state.page = "result"

            st.rerun()

        except Exception as e:

            st.error(f"Prediction error: {e}")


# =====================================================
# 11. PAGE 2 - PREDICTION RESULT
# =====================================================

elif st.session_state.page == "result":

    st.title("🤖 Job Prediction Result")

    st.caption(
        "HR Job Acceptance Prediction System"
    )

    st.divider()

    prediction = st.session_state.prediction

    probability = st.session_state.probability

    st.markdown(
        "<h2 style='text-align:center;'>Candidate Prediction Summary</h2>",
        unsafe_allow_html=True
    )

    with st.container(border=True):

        if prediction == "Placed":

            st.success("✅ Predicted Outcome: PLACED")

            st.markdown(
                "<h1 style='text-align:center;color:#16a34a;'>PLACED</h1>",
                unsafe_allow_html=True
            )

        else:

            st.warning("⚠️ Predicted Outcome: NOT PLACED")

            st.markdown(
                "<h1 style='text-align:center;color:#dc2626;'>NOT PLACED</h1>",
                unsafe_allow_html=True
            )

        st.divider()

        st.subheader("Estimated Placement Probability")

        st.metric(
            "Placement Probability",
            f"{probability:.1%}"
        )

        st.progress(float(probability))

        st.caption(
            "Probability represents the model's estimated likelihood "
            "of the Placed class."
        )

    st.write("")

    c1, c2 = st.columns(2)

    c1.metric("Predicted Class", prediction)

    c2.metric(
        "Not Placed Probability",
        f"{1-probability:.1%}"
    )

    st.divider()

    st.subheader("What would you like to do next?")

    if st.button(
        "⬅️ Back to HR Dashboard",d
        use_container_width=True
    ):

        st.session_state.page = "dashboard"

        st.rerun()
