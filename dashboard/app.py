import joblib
import streamlit as st
import pandas as pd
import plotly.express as px
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Page configuration
st.set_page_config(
    page_title="AI-Based Border Security Dashboard",
    page_icon="🛡️",
    layout="wide"
)

# Load dataset
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "border_security_cleaned.csv")

df = pd.read_csv(DATA_PATH)
# Load trained machine learning model
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "threat_severity_model.pkl"
)

model = joblib.load(MODEL_PATH)


# Evaluate trained model on test data
from sklearn.model_selection import train_test_split

features = [
    "Drone_Detection_Events",
    "AI_Detection_Accuracy",
    "Response_Time_Minutes",
    "Infrastructure_Availability"
]

X = df[features]
y = df["Threat_Severity"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=12345,
    stratify=y
)

y_pred = model.predict(X_test)

model_accuracy = accuracy_score(y_test, y_pred)
model_precision = precision_score(y_test, y_pred, average="weighted")
model_recall = recall_score(y_test, y_pred, average="weighted")
model_f1 = f1_score(y_test, y_pred, average="weighted")


# Dashboard title
st.title("🛡️ AI-Based Border Security Analytics Dashboard")
st.caption("Interactive analysis of simulated border surveillance and incident data.")

st.info(
    "Note: This dashboard uses synthetic data generated for academic analysis. "
    "It does not represent actual border-security incidents or operational statistics."
)

# Sidebar filters
st.sidebar.header("Dashboard Filters")

regions = st.sidebar.multiselect(
    "Select Region",
    options=sorted(df["Region"].unique()),
    default=sorted(df["Region"].unique())
)

technologies = st.sidebar.multiselect(
    "Select Surveillance Technology",
    options=sorted(df["Surveillance_Technology"].unique()),
    default=sorted(df["Surveillance_Technology"].unique())
)

severities = st.sidebar.multiselect(
    "Select Threat Severity",
    options=sorted(df["Threat_Severity"].unique()),
    default=sorted(df["Threat_Severity"].unique())
)

# Apply filters
filtered_df = df[
    (df["Region"].isin(regions)) &
    (df["Surveillance_Technology"].isin(technologies)) &
    (df["Threat_Severity"].isin(severities))
]

# Check filtered data
if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# KPI calculations
total_incidents = len(filtered_df)
avg_accuracy = filtered_df["AI_Detection_Accuracy"].mean()
avg_response = filtered_df["Response_Time_Minutes"].mean()
avg_availability = filtered_df["Infrastructure_Availability"].mean()

# KPI section

# Model Performance Metrics
st.subheader("🤖 Random Forest Model Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", f"{model_accuracy * 100:.2f}%")
m2.metric("Precision", f"{model_precision * 100:.2f}%")
m3.metric("Recall", f"{model_recall * 100:.2f}%")
m4.metric("F1-Score", f"{model_f1 * 100:.2f}%")

# Machine Learning Threat Prediction
st.divider()
st.subheader("🤖 AI-Based Threat Severity Prediction")

st.write("Enter incident details to predict the threat severity.")

with st.form("threat_prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        drone_events = st.number_input(
            "Drone Detection Events",
            min_value=0,
            max_value=50,
            value=8
        )

        ai_accuracy = st.number_input(
            "AI Detection Accuracy (%)",
            min_value=0.0,
            max_value=100.0,
            value=85.0
        )

    with col2:
        response_time = st.number_input(
            "Response Time (Minutes)",
            min_value=0.0,
            max_value=120.0,
            value=20.0
        )

        infrastructure = st.number_input(
            "Infrastructure Availability (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

    predict_button = st.form_submit_button("Predict Threat Severity")

if predict_button:

    input_data = pd.DataFrame([{
        "Drone_Detection_Events": drone_events,
        "AI_Detection_Accuracy": ai_accuracy,
        "Response_Time_Minutes": response_time,
        "Infrastructure_Availability": infrastructure
    }])

    prediction = model.predict(input_data)[0]

    st.success(f"Predicted Threat Severity: {prediction}")

st.subheader("Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Incidents", total_incidents)
col2.metric("Average AI Accuracy", f"{avg_accuracy:.2f}%")
col3.metric("Average Response Time", f"{avg_response:.2f} min")
col4.metric("Infrastructure Availability", f"{avg_availability:.2f}%")

st.divider()

# Row 1: Charts
st.subheader("Incident and Technology Analysis")

chart1, chart2 = st.columns(2)

with chart1:
    severity_counts = filtered_df["Threat_Severity"].value_counts().reset_index()
    severity_counts.columns = ["Threat Severity", "Count"]

    fig1 = px.pie(
        severity_counts,
        names="Threat Severity",
        values="Count",
        title="Threat Severity Distribution",
        hole=0.4
    )
    st.plotly_chart(fig1, width="stretch")

with chart2:
    technology_counts = filtered_df["Surveillance_Technology"].value_counts().reset_index()
    technology_counts.columns = ["Technology", "Count"]

    fig2 = px.bar(
        technology_counts,
        x="Technology",
        y="Count",
        title="Incidents by Surveillance Technology",
        color="Technology"
    )
    st.plotly_chart(fig2, width="stretch")

# Row 2: Performance analysis
st.subheader("Performance Analysis")

chart3, chart4 = st.columns(2)

with chart3:
    fig3 = px.box(
        filtered_df,
        x="Threat_Severity",
        y="Response_Time_Minutes",
        color="Threat_Severity",
        title="Response Time by Threat Severity"
    )
    st.plotly_chart(fig3, width="stretch")

with chart4:
    fig4 = px.scatter(
        filtered_df,
        x="AI_Detection_Accuracy",
        y="Response_Time_Minutes",
        color="Threat_Severity",
        title="AI Accuracy vs Response Time",
        hover_data=["Region", "Surveillance_Technology"]
    )
    st.plotly_chart(fig4, width="stretch")

# Row 3: Regional analysis
st.subheader("Regional Analysis")

region_data = (
    filtered_df.groupby("Region", as_index=False)
    .agg(
        Total_Incidents=("Incident_ID", "count"),
        Average_Response_Time=("Response_Time_Minutes", "mean"),
        Average_AI_Accuracy=("AI_Detection_Accuracy", "mean")
    )
)

fig5 = px.bar(
    region_data,
    x="Region",
    y="Total_Incidents",
    color="Region",
    title="Total Incidents by Region"
)

st.plotly_chart(fig5, width="stretch")

st.dataframe(region_data.round(2), width="stretch")

# Raw data section
st.subheader("Filtered Incident Records")

st.dataframe(filtered_df, width="stretch")

# Download filtered data
csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Dataset",
    data=csv,
    file_name="filtered_border_security_data.csv",
    mime="text/csv"
)

st.caption("Academic project | AI-Based Border Security Analytics")
