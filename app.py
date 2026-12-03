
import streamlit as st
import pandas as pd
import joblib
import json
import os

# Page configuration
st.set_page_config(
    page_title="Bike Demand Forecasting",
    page_icon="🚲",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    font-size: 36px;
    font-weight: bold;
    color: #16324f;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 2px 10px #00000010;
}
</style>
""", unsafe_allow_html=True)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

@st.cache_data
def load_config():
    with open("feature_config.json", "r") as f:
        return json.load(f)

# Header
st.markdown(
    '<div class="title">🚲 Bike Demand Forecasting</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Bike Rental Prediction System</div>',
    unsafe_allow_html=True
)

st.divider()

# Check model
if not os.path.exists("model.joblib") or not os.path.exists("feature_config.json"):
    st.error("Trained model files are missing. Please run train.py first.")
    st.stop()

try:
    import os
import joblib
import streamlit as st

try:
    model_path = os.path.join(os.path.dirname(__file__), "model.joblib")

    if not os.path.exists(model_path):
        st.error("model.joblib file not found")
    else:
        st.write("Model file size:", os.path.getsize(model_path), "bytes")
        model = joblib.load(model_path)
        st.success("Model loaded successfully!")

except Exception as e:
    st.error(f"Model loading error: {type(e).__name__}: {e}")
    config = load_config()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# Sidebar
st.sidebar.title("⚙️ Navigation")

page = st.sidebar.radio(
    "Choose Page",
    ["🏠 Dashboard", "🔮 Predict Demand", "ℹ️ About"]
)

if page == "🏠 Dashboard":

    st.subheader("Welcome to Bike Demand Forecasting")

    st.write(
        "This application uses a Random Forest Machine Learning "
        "algorithm to estimate bike rental demand."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Algorithm", "Random Forest")

    with col2:
        st.metric("Model Status", "Trained")

    with col3:
        st.metric("Input Features", len(config["features"]))

    st.info(
        "Go to Predict Demand to enter weather and time-related "
        "conditions and estimate bike rentals."
    )

elif page == "🔮 Predict Demand":

    st.subheader("🔮 Predict Bike Rental Demand")

    st.write("Enter the conditions below to predict bike demand.")

    user_input = {}

    with st.form("prediction_form"):

        columns = st.columns(2)

        for i, feature in enumerate(config["features"]):

            with columns[i % 2]:

                if feature in config["categorical"]:

                    options = config["categories"].get(
                        feature, []
                    )

                    if options:
                        default = config["defaults"].get(
                            feature, options[0]
                        )

                        index = (
                            options.index(default)
                            if default in options else 0
                        )

                        user_input[feature] = st.selectbox(
                            feature.replace("_", " ").title(),
                            options,
                            index=index
                        )

                    else:
                        user_input[feature] = st.text_input(
                            feature.title()
                        )

                else:
                    default = config["defaults"].get(
                        feature, 0.0
                    )

                    user_input[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        value=float(default)
                    )

        submitted = st.form_submit_button(
            "🚀 Predict Bike Demand",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [user_input],
            columns=config["features"]
        )

        for col in config["numeric"]:
            input_df[col] = pd.to_numeric(
                input_df[col], errors="coerce"
            )

        try:
            prediction = model.predict(input_df)[0]
            prediction = max(0, prediction)

            st.success("Prediction completed successfully!")

            st.markdown("### Estimated Bike Demand")

            st.metric(
                "Predicted Bike Rentals",
                f"{prediction:,.0f} bikes"
            )

            result_df = pd.DataFrame({
                "Category": ["Predicted Bike Demand"],
                "Value": [round(prediction)]
            })

            st.bar_chart(
                result_df.set_index("Category")
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

elif page == "ℹ️ About":

    st.subheader("About This Project")

    st.write("""
    Bike Demand Forecasting is a Machine Learning project
    designed to estimate the number of bikes required
    based on environmental and time-related conditions.

    **Technology Used:**
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Random Forest Regression
    - Streamlit

    **Objective:**

    To predict bike rental demand and help improve
    bike availability and resource planning.
    """)

st.divider()

st.caption(
    "Bike Demand Forecasting | Machine Learning Project"
)