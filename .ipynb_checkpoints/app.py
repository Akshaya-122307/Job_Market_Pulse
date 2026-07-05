import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Job Market Pulse",
    page_icon="💼",
    layout="centered"
)

# -----------------------------
# Load Model & Preprocessor
# -----------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("salary_prediction_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    return model, preprocessor

model, preprocessor = load_artifacts()

# -----------------------------
# Title
# -----------------------------
st.title("💼 Job Market Pulse")
st.markdown("### Salary Prediction")
st.write("Fill in the job details below and click **Predict Salary**.")

# -----------------------------
# User Inputs
# -----------------------------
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

# -----------------------------
# Prediction
# -----------------------------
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
        prediction = model.predict(transformed_input)

        predicted_salary = float(prediction[0])

        st.success("Prediction Successful!")
        st.metric(
            label="Predicted Salary",
            value=f"${predicted_salary:,.2f}"
        )

    except Exception as e:
        st.error("Prediction Failed")
        st.exception(e)

st.markdown("---")
st.caption("Job Market Pulse | Salary Prediction using Machine Learning")