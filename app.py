import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Job Market Pulse",
    page_icon="💼",
    layout="centered"
)

# -------------------------------------------------
# Load Model & Preprocessor
# -------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("salary_prediction_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_artifacts()

# -------------------------------------------------
# Load Dataset
# -------------------------------------------------
df = pd.read_csv("data/ds_salaries.csv")

# -------------------------------------------------
# KPI Cards
# -------------------------------------------------
avg_salary = int(df["salary_in_usd"].mean())
total_jobs = len(df)
top_job = df["job_title"].mode()[0]

# -------------------------------------------------
# Title
# -------------------------------------------------
st.title("💼 Job Market Pulse")
st.markdown("### Salary Prediction")
st.write("Fill in the job details below and click **Predict Salary**.")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Average Salary", f"${avg_salary:,}")

with col2:
    st.metric("Total Jobs", total_jobs)

with col3:
    st.metric("Top Job Role", top_job)

st.markdown("---")

# -------------------------------------------------
# Salary Prediction Inputs
# -------------------------------------------------

work_year = st.selectbox(
    "Work Year",
    [2020, 2021, 2022, 2023, 2024, 2025, 2026],
    index=5
)

experience_level = st.selectbox(
    "Experience Level",
    ["EN", "MI", "SE", "EX"]
)

employment_type = st.selectbox(
    "Employment Type",
    ["FT", "PT", "CT", "FL"]
)

job_title = st.text_input(
    "Job Title",
    value="Data Scientist"
)

employee_residence = st.text_input(
    "Employee Residence (Country Code)",
    value="US"
)

remote_ratio = st.selectbox(
    "Remote Ratio",
    [0, 50, 100],
    index=2
)

company_location = st.text_input(
    "Company Location (Country Code)",
    value="US"
)

company_size = st.selectbox(
    "Company Size",
    ["S", "M", "L"],
    index=1
)

work_mode = st.selectbox(
    "Work Mode",
    ["Onsite", "Hybrid", "Remote"]
)

st.markdown("## Skills")

python_skill = st.checkbox("Python")
sql_skill = st.checkbox("SQL")
machine_learning = st.checkbox("Machine Learning")
deep_learning = st.checkbox("Deep Learning")
tensorflow = st.checkbox("TensorFlow")
pytorch = st.checkbox("PyTorch")
aws = st.checkbox("AWS")
spark = st.checkbox("Spark")
excel = st.checkbox("Excel")
tableau = st.checkbox("Tableau")
data_engineering = st.checkbox("Data Engineering")
analytics = st.checkbox("Analytics")

# -------------------------------------------------
# Prediction
# -------------------------------------------------

if st.button("Predict Salary", use_container_width=True):

    input_df = pd.DataFrame({
        "work_year": [work_year],
        "experience_level": [experience_level],
        "employment_type": [employment_type],
        "job_title": [job_title],
        "employee_residence": [employee_residence],
        "remote_ratio": [remote_ratio],
        "company_location": [company_location],
        "company_size": [company_size],
        "work_mode": [work_mode],
        "python": [int(python_skill)],
        "sql": [int(sql_skill)],
        "machine learning": [int(machine_learning)],
        "deep learning": [int(deep_learning)],
        "tensorflow": [int(tensorflow)],
        "pytorch": [int(pytorch)],
        "aws": [int(aws)],
        "spark": [int(spark)],
        "excel": [int(excel)],
        "tableau": [int(tableau)],
        "data engineering": [int(data_engineering)],
        "analytics": [int(analytics)]
    })

    try:
        transformed_input = preprocessor.transform(input_df)
        prediction = model.predict(transformed_input)[0]

        st.success("Prediction Successful!")
        st.metric("Predicted Salary", f"${prediction:,.2f}")

    except Exception as e:
        st.error("Prediction Failed")
        st.exception(e)

# =================================================
# DASHBOARD VISUALIZATIONS
# =================================================
# -------------------------------------------------
# Salary Distribution
# -------------------------------------------------

st.subheader("Salary Distribution")

fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df["salary_in_usd"], bins=20)
ax.set_xlabel("Salary (USD)")
ax.set_ylabel("Number of Jobs")
ax.set_title("Salary Distribution")

st.pyplot(fig)

# -------------------------------------------------
# Average Salary Trend by Work Year
# -------------------------------------------------

st.subheader("Average Salary Trend by Work Year")

salary_year = df.groupby("work_year")["salary_in_usd"].mean()

fig, ax = plt.subplots(figsize=(8,4))
salary_year.plot(kind="line", marker="o", ax=ax)

ax.set_xlabel("Work Year")
ax.set_ylabel("Average Salary (USD)")
ax.set_title("Average Salary Trend")

st.pyplot(fig)

# -------------------------------------------------
# Average Salary by Experience Level
# -------------------------------------------------

st.subheader("Average Salary by Experience Level")

salary_exp = df.groupby("experience_level")["salary_in_usd"].mean()

fig, ax = plt.subplots(figsize=(6,4))
salary_exp.plot(kind="bar", ax=ax)

ax.set_xlabel("Experience Level")
ax.set_ylabel("Average Salary (USD)")

st.pyplot(fig)

# -------------------------------------------------
# Average Salary by Employment Type
# -------------------------------------------------

st.subheader("Average Salary by Employment Type")

employment_salary = df.groupby("employment_type")["salary_in_usd"].mean()

fig, ax = plt.subplots(figsize=(6,4))
employment_salary.plot(kind="bar", ax=ax)

ax.set_xlabel("Employment Type")
ax.set_ylabel("Average Salary (USD)")

st.pyplot(fig)

# -------------------------------------------------
# Average Salary by Company Size
# -------------------------------------------------

st.subheader("Average Salary by Company Size")

company_salary = df.groupby("company_size")["salary_in_usd"].mean()

fig, ax = plt.subplots(figsize=(6,4))
company_salary.plot(kind="bar", ax=ax)

ax.set_xlabel("Company Size")
ax.set_ylabel("Average Salary (USD)")

st.pyplot(fig)

# -------------------------------------------------
# Average Salary by Remote Ratio
# -------------------------------------------------

st.subheader("Average Salary by Remote Ratio")

remote_salary = df.groupby("remote_ratio")["salary_in_usd"].mean()

fig, ax = plt.subplots(figsize=(6,4))
remote_salary.plot(kind="bar", ax=ax)

ax.set_xlabel("Remote Ratio")
ax.set_ylabel("Average Salary (USD)")

st.pyplot(fig)

# -------------------------------------------------
# Top 10 Highest Paying Job Titles
# -------------------------------------------------

st.subheader("Top 10 Highest Paying Job Titles")

top_jobs = (
    df.groupby("job_title")["salary_in_usd"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

fig, ax = plt.subplots(figsize=(10,5))

top_jobs.plot(kind="bar", ax=ax)

ax.set_xlabel("Job Title")
ax.set_ylabel("Average Salary (USD)")
ax.set_title("Top 10 Highest Paying Job Titles")

plt.xticks(rotation=45, ha="right")

st.pyplot(fig)

# -------------------------------------------------
# Footer
# -------------------------------------------------

st.markdown("---")
st.caption("Job Market Pulse Dashboard")