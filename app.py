
import os
import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bike Demand Forecasting",
    page_icon="🚲",
    layout="wide"
)

# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.joblib")
CONFIG_PATH = os.path.join(BASE_DIR, "feature_config.json")
DATA_PATH = os.path.join(BASE_DIR, "data", "hour.csv")

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}

h1 {
    color: #123456;
}

h2 {
    color: #234567;
}

.stButton > button {
    background-color: #1565C0;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #0D47A1;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    return model


@st.cache_data
def load_config():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r") as file:
        return json.load(file)



@st.cache_data
def load_dataset():
    possible_paths = [
        os.path.join(BASE_DIR, "data", "hour.csv"),
        os.path.join(BASE_DIR, "hour.csv"),
        os.path.join(BASE_DIR, "data", "Hour.csv")
    ]

    for path in possible_paths:
        if os.path.isfile(path):
            return pd.read_csv(path)

    raise FileNotFoundError(
        "Dataset not found. Checked: " + str(possible_paths)
    )



model = None
config = None
df = None

try:
    model = load_model()
    st.sidebar.success("Model loaded successfully!")

except Exception as e:
    st.sidebar.error(
        f"Could not load model: {type(e).__name__}: {e}"
    )

try:
    config = load_config()

except Exception as e:
    st.sidebar.warning(
        f"Could not load configuration: {e}"
    )

try:
    df = load_dataset()

except Exception as e:
    st.sidebar.warning(
        f"Could not load dataset: {e}"
    )

# ==========================================
# HEADER
# ==========================================

st.title("🚲 Bike Demand Forecasting System")

st.markdown("""
### Machine Learning Based Bike Rental Prediction

This application uses machine learning to estimate bike rental demand
based on weather conditions, time, and environmental factors.
""")

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🚲 Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Demand Prediction",
        "About Project"
    ]
)

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Bike Demand Dashboard")

    if df is None:
        st.error(
            "Dataset could not be loaded. "
            "Check that data/hour.csv exists in your GitHub repository."
        )

    else:

        total_rentals = (
            df["cnt"].sum()
            if "cnt" in df.columns
            else df["count"].sum()
            if "count" in df.columns
            else 0
        )

        average_rentals = (
            df["cnt"].mean()
            if "cnt" in df.columns
            else df["count"].mean()
            if "count" in df.columns
            else 0
        )

        maximum_rentals = (
            df["cnt"].max()
            if "cnt" in df.columns
            else df["count"].max()
            if "count" in df.columns
            else 0
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Bike Rentals",
            f"{total_rentals:,.0f}"
        )

        col2.metric(
            "Average Rentals",
            f"{average_rentals:,.0f}"
        )

        col3.metric(
            "Maximum Rentals",
            f"{maximum_rentals:,.0f}"
        )

        st.divider()

        st.subheader("📈 Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        target_col = (
            "cnt" if "cnt" in df.columns
            else "count" if "count" in df.columns
            else None
        )

        if target_col:

            st.subheader("🚲 Bike Rental Distribution")

            st.bar_chart(
                df[target_col].head(50)
            )

            if "hr" in df.columns:

                st.subheader("⏰ Hourly Bike Demand")

                hourly_data = (
                    df.groupby("hr")[target_col]
                    .mean()
                )

                st.line_chart(hourly_data)

            if "weekday" in df.columns:

                st.subheader("📅 Weekday Bike Demand")

                weekday_data = (
                    df.groupby("weekday")[target_col]
                    .mean()
                )

                st.bar_chart(weekday_data)

# ==========================================
# DEMAND PREDICTION
# ==========================================

elif page == "Demand Prediction":

    st.header("🔮 Predict Bike Demand")

    if model is None:

        st.error(
            "Prediction is unavailable because the model "
            "could not be loaded."
        )

        st.info(
            "Check the model-loading error in the sidebar."
        )

    else:

        st.write(
            "Enter the environmental and time details "
            "to estimate bike rental demand."
        )

        col1, col2 = st.columns(2)

        with col1:

            season = st.selectbox(
                "Season",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Spring",
                    2: "Summer",
                    3: "Fall",
                    4: "Winter"
                }[x]
            )

            year = st.selectbox(
                "Year",
                [0, 1],
                format_func=lambda x: {
                    0: "2011",
                    1: "2012"
                }[x]
            )

            month = st.slider(
                "Month",
                1, 12, 6
            )

            hour = st.slider(
                "Hour",
                0, 23, 12
            )

            holiday = st.selectbox(
                "Holiday",
                [0, 1],
                format_func=lambda x: "Yes" if x else "No"
            )

            weekday = st.selectbox(
                "Weekday",
                list(range(7))
            )

        with col2:

            workingday = st.selectbox(
                "Working Day",
                [0, 1],
                format_func=lambda x: "Yes" if x else "No"
            )

            weather = st.selectbox(
                "Weather Condition",
                [1, 2, 3, 4]
            )

            temperature = st.slider(
                "Temperature",
                0.0, 1.0, 0.5
            )

            feeling_temperature = st.slider(
                "Feels Like Temperature",
                0.0, 1.0, 0.5
            )

            humidity = st.slider(
                "Humidity",
                0.0, 1.0, 0.5
            )

            windspeed = st.slider(
                "Windspeed",
                0.0, 1.0, 0.2
            )

        # Prediction button

        if st.button(
            "Predict Bike Demand",
            use_container_width=True
        ):

            try:

                # Standard Bike Sharing Dataset features
                feature_values = {
                    "season": season,
                    "yr": year,
                    "mnth": month,
                    "hr": hour,
                    "holiday": holiday,
                    "weekday": weekday,
                    "workingday": workingday,
                    "weathersit": weather,
                    "temp": temperature,
                    "atemp": feeling_temperature,
                    "hum": humidity,
                    "windspeed": windspeed
                }

                # Use saved feature configuration if available
                if isinstance(config, dict):

                    feature_names = config.get(
                        "features",
                        config.get("feature_names")
                    )

                else:
                    feature_names = None

                if not feature_names:
                    feature_names = list(feature_values.keys())

                missing_features = [
                    name for name in feature_names
                    if name not in feature_values
                ]

                if missing_features:
                    raise ValueError(
                        "Unsupported model features: "
                        + ", ".join(missing_features)
                    )

                input_data = pd.DataFrame(
                    [[feature_values[name]
                      for name in feature_names]],
                    columns=feature_names
                )

                prediction = model.predict(input_data)

                predicted_demand = max(
                    0, int(round(float(prediction[0])))
                )

                st.success("Prediction completed!")

                st.metric(
                    "Predicted Bike Rentals",
                    f"{predicted_demand:,} bikes"
                )

                st.info(
                    "This is an estimated demand based on "
                    "the trained machine learning model."
                )

            except Exception as e:

                st.error(
                    f"Prediction error: {type(e).__name__}: {e}"
                )

# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.header("📘 About the Project")

    st.markdown("""
    ### Bike Demand Forecasting Using Machine Learning

    **Objective:**

    To predict the number of bikes that may be rented
    based on environmental and seasonal conditions.

    **Technologies Used:**

    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Joblib
    - Machine Learning

    **Machine Learning Model:**

    The trained model is loaded from `model.joblib`.

    **Dataset:**

    The application uses the Bike Sharing Dataset.

    **Applications:**

    - Bike rental management
    - Demand estimation
    - Resource planning
    - Transportation analysis

    """)

    st.divider()

    st.subheader("Project Information")

    st.write("Project: Bike Demand Forecasting")
    st.write("Platform: Streamlit")
    st.write("Language: Python")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center>Bike Demand Forecasting | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
