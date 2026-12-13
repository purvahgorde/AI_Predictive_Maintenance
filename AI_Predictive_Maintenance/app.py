
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

# =====================================================
# PROJECT FILE PATHS
# =====================================================

# Folder containing this app.py file
BASE_DIR = Path(__file__).resolve().parent

# Also check the parent folder because the GitHub repository
# currently contains an inner AI_Predictive_Maintenance folder.
SEARCH_DIRS = [BASE_DIR, BASE_DIR.parent]


def find_project_file(relative_path):
    """
    Find a project file relative to app.py or its parent folder.
    This supports both local execution and the current GitHub
    nested-folder structure.
    """
    for folder in SEARCH_DIRS:
        candidate = folder / relative_path
        if candidate.is_file():
            return candidate

    # Return the expected location so the error message is useful.
    return BASE_DIR / relative_path


DATA_PATH = find_project_file("predictive_maintenance_correct.csv")
MODEL_PATH = find_project_file("models/random_forest_model.pkl")
SCALER_PATH = find_project_file("models/scaler.pkl")

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PredictAI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.html("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

.block-container {
    max-width: 1250px;
    padding-top: 3.5rem;
    padding-bottom: 2rem;
}

/* Brand */
.brand-title {
    font-size: 36px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.brand-subtitle {
    color: #94a3b8;
    font-size: 12px;
    letter-spacing: 2px;
    margin-bottom: 22px;
}

/* Simple, bold and larger navigation */
.st-key-top-navigation div[data-testid="stButton"] button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #f1f5f9 !important;

    font-size: 20px !important;
    font-weight: 800 !important;

    padding: 10px 8px !important;
    min-height: 48px !important;
}

.st-key-top-navigation div[data-testid="stButton"] button:hover {
    color: #38bdf8 !important;
    background: transparent !important;
}

.st-key-top-navigation div[data-testid="stButton"] button:focus {
    outline: none !important;
    box-shadow: none !important;
    
}

/* Hero section */
.hero-box {
    background: linear-gradient(120deg, #14243d, #123c59);
    border: 1px solid #245276;
    border-radius: 18px;
    padding: 48px 42px;
    margin: 20px 0 30px 0;
}

.hero-tag {
    color: #38bdf8;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #ffffff;
    font-size: 43px;
    font-weight: 800;
    line-height: 1.2;
    margin-top: 20px;
}

.hero-description {
    color: #cbd5e1;
    font-size: 17px;
    line-height: 1.8;
    max-width: 780px;
    margin-top: 18px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #151f32;
    border: 1px solid #293b55;
    border-radius: 12px;
    padding: 20px;
}

/* Footer */
.footer {
    color: #94a3b8;
    text-align: center;
    font-size: 13px;
    padding: 25px 0 10px 0;
}

</style>
""")


# =====================================================
# 3. LOAD DATASET AND MODEL
# =====================================================

@st.cache_data
def load_data():

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            "Dataset file was not found. Expected file: "
            f"{DATA_PATH}. Make sure predictive_maintenance_correct.csv "
            "is committed to GitHub in the project folder."
        )

    df = pd.read_csv(DATA_PATH)

    return df


@st.cache_resource
def load_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Random Forest model file was not found. Expected file: "
            f"{MODEL_PATH}. Make sure models/random_forest_model.pkl "
            "is committed to GitHub."
        )

    if not SCALER_PATH.is_file():
        raise FileNotFoundError(
            "Scaler file was not found. Expected file: "
            f"{SCALER_PATH}. Make sure models/scaler.pkl "
            "is committed to GitHub."
        )

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


# =====================================================
# 4. BRAND AND TOP NAVIGATION
# =====================================================

st.markdown(
    '<div class="brand-title">⚙️ PredictAI</div>'
    '<div class="brand-subtitle">'
    'INTELLIGENT INDUSTRIAL MONITORING SYSTEM'
    '</div>',
    unsafe_allow_html=True
)


# Initialize navigation state
if "page" not in st.session_state:
    st.session_state.page = "Home"


# Navigation buttons
with st.container(key="top-navigation"):

    nav1, nav2, nav3, nav4 = st.columns(4)

    with nav1:
        if st.button("Home", key="nav_home", type="tertiary", width="stretch"):
            st.session_state.page = "Home"
            st.rerun()

    with nav2:
        if st.button("Dashboard", key="nav_dashboard", type="tertiary", width="stretch"):
            st.session_state.page = "Dashboard"
            st.rerun()

    with nav3:
        if st.button("Model Comparison", key="nav_comparison", type="tertiary", width="stretch"):
            st.session_state.page = "Model Comparison"
            st.rerun()

    with nav4:
        if st.button("Predict Failure", key="nav_predict", type="tertiary", width="stretch"):
            st.session_state.page = "Predict Failure"
            st.rerun()


# Current selected page
page = st.session_state.page

st.divider()


# =====================================================
# 5. HOME PAGE
# =====================================================

if page == "Home":

    # Hero section
    st.html("""
    <div class="hero-box">

        <div class="hero-tag">
            INTELLIGENT INDUSTRIAL MONITORING
        </div>

        <div class="hero-title">
            Predict Failures.<br>
            Prevent Downtime.
        </div>

        <div class="hero-description">
            An AI-powered predictive maintenance system
            that analyzes machine sensor readings and
            identifies potential failures using Machine Learning.

            <br><br>

            Make smarter maintenance decisions with
            data-driven predictions.
        </div>

    </div>
    """)

    # Project overview
    st.subheader("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Dataset Records", "10,000")

    with col2:
        st.metric("Input Features", "5")

    with col3:
        st.metric("ML Algorithms", "5")

    with col4:
        st.metric("Best Test Accuracy", "97.05%")

    st.write("")

    # Introduction
    st.subheader("⚙️ What is Predictive Maintenance?")

    st.write("""
    Predictive maintenance uses machine data and Machine Learning
    techniques to identify potential equipment failures.

    Instead of waiting for a machine to break down, this system
    analyzes operating conditions and predicts whether a failure
    may occur.

    This can help reduce unexpected downtime and support
    better maintenance planning.
    """)

    st.write("")

    # Key capabilities
    st.subheader("🚀 Key Capabilities")

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("### 📈 Data Analysis")
            st.write("""
            Explore machine sensor data, statistical
            information and visualizations.
            """)

    with col2:
        with st.container(border=True):
            st.markdown("### 🧠 Model Evaluation")
            st.write("""
            Compare five Machine Learning algorithms
            using classification performance metrics.
            """)

    with col3:
        with st.container(border=True):
            st.markdown("### ⚙️ Failure Prediction")
            st.write("""
            Enter machine sensor readings and receive
            a machine failure prediction.
            """)

    st.write("")

    # Sensor parameters
    st.subheader("🔍 Sensor Parameters Used")

    sensor_col1, sensor_col2 = st.columns(2)

    with sensor_col1:
        st.markdown("""
        - Air Temperature (K)
        - Process Temperature (K)
        - Rotational Speed (rpm)
        """)

    with sensor_col2:
        st.markdown("""
        - Torque (Nm)
        - Tool Wear (min)
        """)

    st.divider()

    st.html("""
    <div class="footer">
        AI-Based Predictive Maintenance System<br>
        Developed using Python | Scikit-learn | Streamlit
    </div>
    """)


# =====================================================
# 6. DATASET DASHBOARD
# =====================================================

elif page == "Dashboard":

    df = load_data()

    st.title("📊 Machine Data Analytics Dashboard")

    st.write("""
    Explore machine sensor readings, dataset statistics
    and machine failure distribution.
    """)

    st.divider()

    # ---------------------------------
    # Dataset overview
    # ---------------------------------

    st.subheader("Dataset Overview")

    total_records = len(df)

    sensor_features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    total_features = len(sensor_features)

    failure_count = int(df["Machine failure"].sum())

    normal_count = total_records - failure_count

    failure_percentage = (
        failure_count / total_records
    ) * 100

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Records", f"{total_records:,}")

    with col2:
        st.metric("Input Features", total_features)

    with col3:
        st.metric("Normal Records", f"{normal_count:,}")

    with col4:
        st.metric("Failure Records", f"{failure_count:,}")

    st.divider()

    # ---------------------------------
    # Failure distribution
    # ---------------------------------

    st.subheader("Machine Failure Distribution")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Failure Class Distribution")

        failure_data = pd.DataFrame({
            "Machine Status": ["Normal", "Failure"],
            "Records": [normal_count, failure_count]
        })

        st.bar_chart(
            failure_data.set_index("Machine Status")
        )

    with col2:

        st.write("Failure Statistics")

        st.metric(
            "Machine Failure Rate",
            f"{failure_percentage:.2f}%"
        )

        st.metric(
            "Normal Operation Rate",
            f"{100 - failure_percentage:.2f}%"
        )

        st.warning("""
        The dataset is imbalanced because machine failure
        records are much fewer than normal records.
        """)

    st.divider()

    # ---------------------------------
    # Sensor feature analysis
    # ---------------------------------

    st.subheader("Sensor Feature Analysis")

    selected_feature = st.selectbox(
        "Select Sensor Parameter",
        sensor_features
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        df[selected_feature],
        bins=30,
        edgecolor="black"
    )

    ax.set_title(f"Distribution of {selected_feature}")
    ax.set_xlabel(selected_feature)
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    plt.close(fig)

    st.divider()

    # ---------------------------------
    # Statistical summary
    # ---------------------------------

    st.subheader("Statistical Summary")

    summary = df[sensor_features].describe().round(2)

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.divider()

    # ---------------------------------
    # Dataset preview
    # ---------------------------------

    st.subheader("Dataset Preview")

    selected_status = st.selectbox(
        "Filter Machine Status",
        ["All Records", "Normal", "Failure"]
    )

    if selected_status == "Normal":

        filtered_df = df[df["Machine failure"] == 0]

    elif selected_status == "Failure":

        filtered_df = df[df["Machine failure"] == 1]

    else:

        filtered_df = df

    st.write(f"Showing {len(filtered_df):,} records")

    st.dataframe(
        filtered_df.head(20),
        use_container_width=True
    )

    st.divider()

    st.caption(
        "Dataset: AI4I 2020 Predictive Maintenance Dataset | "
        "Source: UCI Machine Learning Repository"
    )



# =====================================================
# 7. MODEL COMPARISON PAGE
# =====================================================

elif page == "Model Comparison":

    st.title("🧠 Machine Learning Model Comparison")

    st.write("""
    Compare the performance of five classification algorithms
    trained for machine failure prediction.
    """)

    st.divider()

    # ---------------------------------
    # 1. MODEL PERFORMANCE DATA
    # ---------------------------------

    model_data = pd.DataFrame({

        "Model": [
            "Decision Tree",
            "Random Forest",
            "Logistic Regression",
            "KNN",
            "SVM"
        ],

        "Accuracy": [
            0.9615,
            0.9705,
            0.8400,
            0.9445,
            0.9215
        ],

        "Precision": [
            0.413043,
            0.510870,
            0.137255,
            0.316176,
            0.260000
        ],

        "Recall": [
            0.622951,
            0.770492,
            0.803279,
            0.704918,
            0.852459
        ],

        "F1 Score": [
            0.496732,
            0.614380,
            0.234450,
            0.436548,
            0.398467
        ]
    })

    # ---------------------------------
    # 2. BEST MODEL HIGHLIGHTS
    # ---------------------------------

    st.subheader("🏆 Best Model Performance")

    best_accuracy_model = model_data.loc[
        model_data["Accuracy"].idxmax()
    ]

    best_recall_model = model_data.loc[
        model_data["Recall"].idxmax()
    ]

    best_f1_model = model_data.loc[
        model_data["F1 Score"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Best Accuracy",
            f"{best_accuracy_model['Accuracy'] * 100:.2f}%",
            best_accuracy_model["Model"]
        )

    with col2:
        st.metric(
            "Best Recall",
            f"{best_recall_model['Recall'] * 100:.2f}%",
            best_recall_model["Model"]
        )

    with col3:
        st.metric(
            "Best F1 Score",
            f"{best_f1_model['F1 Score'] * 100:.2f}%",
            best_f1_model["Model"]
        )

    st.divider()

    # ---------------------------------
    # 3. PERFORMANCE TABLE
    # ---------------------------------

    st.subheader("📋 Model Performance Metrics")

    display_data = model_data.copy()

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    for column in metric_columns:
        display_data[column] = (
            display_data[column] * 100
        ).round(2).astype(str) + "%"

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "All values are calculated on the original, untouched test set."
    )

    st.divider()

    # ---------------------------------
    # 4. INTERACTIVE METRIC COMPARISON
    # ---------------------------------

    st.subheader("📊 Compare Model Performance")

    selected_metric = st.selectbox(
        "Select Performance Metric",
        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]
    )

    chart_data = model_data[
        ["Model", selected_metric]
    ].set_index("Model")

    chart_data = chart_data * 100

    st.bar_chart(
        chart_data,
        y=selected_metric,
        y_label=f"{selected_metric} (%)"
    )

    st.divider()

    # ---------------------------------
    # 5. TRAINING VS TESTING ACCURACY
    # ---------------------------------

    st.subheader("Training vs Testing Accuracy")

    accuracy_comparison = pd.DataFrame({

        "Model": [
            "Decision Tree",
            "Random Forest",
            "Logistic Regression",
            "KNN",
            "SVM"
        ],

        "Training Accuracy": [
            1.0000,
            1.0000,
            0.8240,
            0.97325,
            0.921375
        ],

        "Testing Accuracy": [
            0.9615,
            0.9705,
            0.8400,
            0.9445,
            0.9215
        ]

    })

    accuracy_display = accuracy_comparison.copy()

    accuracy_display["Training Accuracy"] = (
        accuracy_display["Training Accuracy"] * 100
    ).round(2).astype(str) + "%"

    accuracy_display["Testing Accuracy"] = (
        accuracy_display["Testing Accuracy"] * 100
    ).round(2).astype(str) + "%"

    st.dataframe(
        accuracy_display,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # ---------------------------------
    # 6. FINAL MODEL SELECTION
    # ---------------------------------

    st.subheader("🎯 Selected Model: Random Forest")

    st.success(
        "Random Forest achieved the highest test accuracy "
        "and the highest F1-score among the five models."
    )

    st.write("""
    **Why Random Forest?**

    - Highest test accuracy: 97.05%
    - Highest precision: 51.09%
    - Highest F1-score: 61.44%
    - Failure-class recall: 77.05%

    Random Forest provides a useful balance between
    identifying failures and reducing false alarms
    compared with the other models in this experiment.
    """)

    st.warning("""
    Important: The dataset is imbalanced. Accuracy alone
    is not sufficient for evaluating machine failure prediction.

    SVM achieved the highest failure-class recall (85.25%),
    while Random Forest achieved the highest F1-score (61.44%).
    """)

    st.divider()

    st.caption(
        "Model evaluation: Accuracy, Precision, Recall and F1-score | "
        "Test dataset: 2,000 records"
    )




elif page == "Predict Failure":

    st.title("⚙️ Machine Failure Prediction")

    st.write(
        "Enter the machine sensor readings below to predict "
        "whether the machine is likely to fail."
    )

    st.divider()

    # Load trained model and scaler
    model, scaler = load_model()

    st.subheader("Enter Sensor Readings")

    # Create input form
    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=295.0,
                max_value=304.0,
                value=300.0,
                step=0.1
            )

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1168,
                max_value=2886,
                value=1500,
                step=1
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0,
                max_value=253,
                value=100,
                step=1
            )

        with col2:
            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=305.0,
                max_value=314.0,
                value=310.0,
                step=0.1
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=3.8,
                max_value=76.6,
                value=40.0,
                step=0.1
            )

        st.divider()

        predict_button = st.form_submit_button(
            "🔍 Predict Machine Failure",
            use_container_width=True
        )

    # Prediction logic
    if predict_button:

        # Create DataFrame with the same feature names and order
        input_data = pd.DataFrame([{
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }])

        # Apply the saved scaler
        input_scaled = scaler.transform(input_data)

        # Make prediction
        prediction = int(model.predict(input_scaled)[0])

        # Get prediction probabilities
        probabilities = model.predict_proba(input_scaled)[0]
        failure_probability = probabilities[1] * 100
        normal_probability = probabilities[0] * 100

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:

            st.error(
                "⚠️ Machine Failure Predicted"
            )

            st.write(
                "The model predicts that the machine may experience "
                "a failure. Consider inspecting the machine."
            )

        else:

            st.success(
                "✅ No Machine Failure Predicted"
            )

            st.write(
                "The model predicts that the machine is operating "
                "without a failure according to its learned patterns."
            )

        # Display probability
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Failure Class Probability",
                f"{failure_probability:.2f}%"
            )

        with result_col2:
            st.metric(
                "Normal Class Probability",
                f"{normal_probability:.2f}%"
            )

        st.progress(float(failure_probability / 100))

        st.caption(
            "Note: These percentages are Random Forest model probabilities, "
            "not guaranteed real-world failure probabilities. "
            "This application is a demonstration and should not replace "
            "industrial safety inspections."
        )

        # Display entered sensor values
        with st.expander("View Entered Sensor Readings"):

            st.dataframe(
                input_data,
                use_container_width=True
            )



#  streamlit run app.py
