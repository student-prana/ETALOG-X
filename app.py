
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="ETALOG-X | AI Log Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5e7eb;
}

/* Main content */

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #111a2e;
    border-right: 1px solid #26334d;
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

/* Main headings */

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Metric cards */

.metric-card {
    background: linear-gradient(145deg, #17243b, #111a2e);
    border: 1px solid #293a58;
    border-radius: 14px;
    padding: 22px;
    min-height: 130px;
    margin-bottom: 12px;
}

.metric-label {
    font-size: 13px;
    color: #94a3b8;
    margin-bottom: 12px;
}

.metric-value {
    font-size: 30px;
    font-weight: 800;
    color: #f8fafc;
}

.metric-description {
    font-size: 12px;
    color: #94a3b8;
    margin-top: 7px;
}

/* Section cards */

.section-card {
    background: #111a2e;
    border: 1px solid #26334d;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 18px;
}

/* Status labels */

.status-normal {
    color: #34d399;
    font-weight: 700;
}

.status-anomaly {
    color: #fb7185;
    font-weight: 700;
}

/* Sidebar branding */

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #60a5fa;
    margin-bottom: 0px;
}

.brand-subtitle {
    font-size: 11px;
    color: #94a3b8;
    letter-spacing: 2px;
    margin-bottom: 25px;
}

/* Buttons */

.stButton > button {
    border-radius: 9px;
    border: 1px solid #3b82f6;
    background: #2563eb;
    color: white;
    font-weight: 600;
    min-height: 42px;
}

.stButton > button:hover {
    background: #1d4ed8;
    border-color: #60a5fa;
    color: white;
}

/* Inputs */

.stTextInput input,
.stSelectbox div[data-baseweb="select"],
.stTextArea textarea {
    background-color: #17243b;
    color: white;
    border-color: #334155;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: #17243b;
    border: 1px dashed #3b82f6;
    border-radius: 12px;
    padding: 12px;
}

/* Tables */

[data-testid="stDataFrame"] {
    border: 1px solid #26334d;
    border-radius: 10px;
}

/* Divider */

hr {
    border-color: #26334d;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# 3. SESSION STATE
# ==========================================================

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "uploaded_data" not in st.session_state:
    st.session_state.uploaded_data = None

if "data_source" not in st.session_state:
    st.session_state.data_source = "Demo Data"

# ==========================================================
# 4. DEMO DATA GENERATION
# ==========================================================

def generate_demo_data():

    np.random.seed(42)

    messages = [
        "User login successful",
        "Database connection established",
        "Payment transaction completed",
        "Request processed successfully",
        "User session created",
        "Database connection failed",
        "Memory overflow detected",
        "Request timeout error",
        "Server connection refused",
        "Authentication failure",
        "CPU utilization exceeded threshold",
        "Disk space critically low"
    ]

    domains = [
        "HDFS",
        "BGL",
        "Thunderbird",
        "OpenStack"
    ]

    records = []

    for i in range(150):

        anomaly = np.random.choice(
            [0, 1],
            p=[0.82, 0.18]
        )

        if anomaly == 1:
            message = np.random.choice(messages[5:])
        else:
            message = np.random.choice(messages[:5])

        records.append({
            "Timestamp": (
                datetime.now() -
                timedelta(minutes=i * 5)
            ).strftime("%Y-%m-%d %H:%M:%S"),

            "Domain": np.random.choice(domains),

            "Log_Message": message,

            "Prediction": (
                "Anomaly" if anomaly == 1 else "Normal"
            ),

            "Confidence": round(
                np.random.uniform(0.75, 0.99), 2
            ),

            "Event_ID": f"EVT-{1000+i}"
        })

    return pd.DataFrame(records)

# ==========================================================
# 5. DATA LOADING
# ==========================================================

def get_data():

    if st.session_state.uploaded_data is not None:
        return st.session_state.uploaded_data.copy()

    return generate_demo_data()

df = get_data()

# ==========================================================
# 6. SIDEBAR NAVIGATION
# ==========================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">ETALOG-X</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-subtitle">AI LOG INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### MAIN MENU")

    menu_items = [
        "Dashboard",
        "Log Data",
        "MAML Model",
        "Anomaly Detection",
        "Analytics",
        "Settings"
    ]

    selected_page = st.radio(
        "Navigation",
        menu_items,
        label_visibility="collapsed",
        key="navigation"
    )

    st.session_state.page = selected_page

    st.markdown("---")

    st.markdown("### SYSTEM STATUS")

    st.success("Frontend Online")

    st.info("Demo Mode Active" if
            st.session_state.uploaded_data is None
            else "Uploaded Data Active")

    st.markdown("---")

    st.caption("ETALOG-X Version 1.0")

    st.caption("Cross-Domain Log Anomaly Detection")

    st.caption("Powered by MAML Research")

# ==========================================================
# 7. COMMON DASHBOARD FUNCTIONS
# ==========================================================

def page_header(title, description):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )

def metric_card(label, value, description):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)

def get_prediction_column(data):

    candidates = [
        "Prediction",
        "prediction",
        "Status",
        "status",
        "Anomaly",
        "anomaly"
    ]

    for col in candidates:
        if col in data.columns:
            return col

    return None

def normalize_predictions(data):

    col = get_prediction_column(data)

    if col is None:
        return None

    def convert(value):

        value = str(value).strip().lower()

        if value in ["1", "anomaly", "abnormal", "true"]:
            return "Anomaly"

        if value in ["0", "normal", "false"]:
            return "Normal"

        return "Unknown"

    return data[col].apply(convert)

# ==========================================================
# 8. DASHBOARD PAGE
# ==========================================================

if st.session_state.page == "Dashboard":

    page_header(
        "System Overview",
        "Monitor log activities, anomaly detection and cross-domain intelligence."
    )

    total_logs = len(df)

    predictions = normalize_predictions(df)

    if predictions is not None:

        normal_logs = (predictions == "Normal").sum()

        anomaly_logs = (predictions == "Anomaly").sum()

        unknown_logs = (predictions == "Unknown").sum()

    else:

        normal_logs = 0
        anomaly_logs = 0
        unknown_logs = total_logs

    anomaly_rate = (
        anomaly_logs / total_logs * 100
        if total_logs > 0 else 0
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL LOGS",
            f"{total_logs:,}",
            "Records available"
        )

    with c2:
        metric_card(
            "NORMAL LOGS",
            f"{normal_logs:,}",
            "Normal predictions"
        )

    with c3:
        metric_card(
            "ANOMALIES",
            f"{anomaly_logs:,}",
            "Abnormal predictions"
        )

    with c4:
        metric_card(
            "ANOMALY RATE",
            f"{anomaly_rate:.2f}%",
            "Percentage of total logs"
        )

    st.markdown("")

    # CHARTS

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Log Classification")

        if predictions is not None:

            pie_data = pd.DataFrame({
                "Status": ["Normal", "Anomaly", "Unknown"],
                "Count": [
                    normal_logs,
                    anomaly_logs,
                    unknown_logs
                ]
            })

            fig = px.pie(
                pie_data,
                names="Status",
                values="Count",
                hole=0.65,
                color="Status",
                color_discrete_map={
                    "Normal": "#10b981",
                    "Anomaly": "#f43f5e",
                    "Unknown": "#64748b"
                }
            )

            fig.update_layout(
                paper_bgcolor="#111a2e",
                plot_bgcolor="#111a2e",
                font_color="#e2e8f0",
                margin=dict(t=20, b=20, l=10, r=10),
                legend=dict(orientation="h")
            )

            st.plotly_chart(fig, use_container_width=True)

        else:

            st.info(
                "No prediction labels found. "
                "Connect your trained anomaly detection model."
            )

    with col2:

        st.markdown("### Domain Distribution")

        if "Domain" in df.columns:

            domain_data = df["Domain"].value_counts().reset_index()

            domain_data.columns = ["Domain", "Count"]

            fig = px.bar(
                domain_data,
                x="Domain",
                y="Count",
                color="Domain",
                text="Count"
            )

            fig.update_layout(
                paper_bgcolor="#111a2e",
                plot_bgcolor="#111a2e",
                font_color="#e2e8f0",
                showlegend=False,
                margin=dict(t=20, b=20, l=10, r=10)
            )

            fig.update_traces(
                marker_line_width=0,
                textposition="outside"
            )

            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # RECENT LOGS

    st.markdown("### Recent Log Activities")

    if predictions is not None:

        recent = df.copy()

        recent["Detection Status"] = predictions

        st.dataframe(
            recent.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.dataframe(
            df.head(10),
            use_container_width=True,
            hide_index=True
        )

# ==========================================================
# 9. LOG DATA MANAGEMENT PAGE
# ==========================================================

elif st.session_state.page == "Log Data":

    page_header(
        "Log Data Management",
        "Upload, inspect and manage log datasets from multiple domains."
    )

    st.markdown("### Upload Log Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV log file",
        type=["csv"],
        help="Upload your HDFS, BGL, Thunderbird or OpenStack CSV file."
    )

    col1, col2 = st.columns(2)

    with col1:

        if uploaded_file is not None:

            try:

                uploaded_df = pd.read_csv(uploaded_file)

                st.session_state.uploaded_data = uploaded_df

                st.session_state.data_source = uploaded_file.name

                st.success("Dataset uploaded successfully!")

            except Exception as e:

                st.error(f"Unable to read CSV file: {e}")

    with col2:

        if st.button("Load Demo Dataset", use_container_width=True):

            st.session_state.uploaded_data = None

            st.session_state.data_source = "Demo Data"

            st.success("Demo dataset loaded.")

            st.rerun()

    st.markdown("---")

    current_data = get_data()

    st.markdown("### Dataset Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "TOTAL RECORDS",
            f"{len(current_data):,}",
            "Number of log entries"
        )

    with c2:
        metric_card(
            "TOTAL COLUMNS",
            str(len(current_data.columns)),
            "Available features"
        )

    with c3:
        metric_card(
            "DATA SOURCE",
            "Demo" if st.session_state.uploaded_data is None else "CSV",
            str(st.session_state.data_source)
        )

    st.markdown("### Dataset Preview")

    st.dataframe(
        current_data.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Dataset Statistics")

    st.dataframe(
        current_data.describe(include="all").fillna("-"),
        use_container_width=True
    )

    csv_data = current_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Current Dataset",
        data=csv_data,
        file_name="etalogx_dataset.csv",
        mime="text/csv"
    )

# ==========================================================
# 10. MAML MODEL PAGE
# ==========================================================

elif st.session_state.page == "MAML Model":

    page_header(
        "MAML Meta-Learning",
        "Configure and monitor the cross-domain learning model."
    )

    st.markdown("### Model Information")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "ALGORITHM",
            "MAML",
            "Model-Agnostic Meta-Learning"
        )

    with c2:
        metric_card(
            "MODEL TYPE",
            "Neural Network",
            "Log classification"
        )

    with c3:
        metric_card(
            "LEARNING MODE",
            "Few-Shot",
            "Fast domain adaptation"
        )

    st.markdown("---")

    st.markdown("### Domain Configuration")

    domains = [
        "HDFS",
        "BGL",
        "Thunderbird",
        "OpenStack"
    ]

    selected_domains = st.multiselect(
        "Select meta-training domains",
        domains,
        default=["HDFS", "BGL", "Thunderbird"]
    )

    target_domain = st.selectbox(
        "Select target domain",
        domains,
        index=3
    )

    st.markdown("### Training Parameters")

    col1, col2 = st.columns(2)

    with col1:

        epochs = st.slider(
            "Meta-training iterations",
            min_value=10,
            max_value=500,
            value=100,
            step=10
        )

        learning_rate = st.number_input(
            "Inner learning rate",
            min_value=0.0001,
            max_value=0.1,
            value=0.01,
            format="%.4f"
        )

    with col2:

        meta_lr = st.number_input(
            "Outer learning rate",
            min_value=0.0001,
            max_value=0.1,
            value=0.001,
            format="%.4f"
        )

        shot_size = st.selectbox(
            "Few-shot support examples",
            [5, 10, 20, 50, 100],
            index=1
        )

    st.markdown("---")

    st.markdown("### Training Configuration Summary")

    st.write("Selected training domains:", selected_domains)

    st.write("Target domain:", target_domain)

    st.write("Meta-training iterations:", epochs)

    st.write("Support examples:", shot_size)

    if target_domain in selected_domains:
        st.warning(
            "For an unseen-domain evaluation, remove the target domain "
            "from the meta-training domains."
        )

    if st.button("Start Model Training", use_container_width=True):

        if len(selected_domains) == 0:

            st.error("Select at least one training domain.")

        elif target_domain in selected_domains:

            st.error("Choose a target domain outside the training domains.")

        else:

            st.info(
                "This is a frontend configuration screen. "
                "Connect the MAML training backend to start actual training."
            )

# ==========================================================
# 11. ANOMALY DETECTION PAGE
# ==========================================================

elif st.session_state.page == "Anomaly Detection":

    page_header(
        "Anomaly Detection Center",
        "Inspect log predictions and identify abnormal application behaviour."
    )

    st.markdown("### Detection Filters")

    col1, col2 = st.columns(2)

    with col1:

        if "Domain" in df.columns:

            domain_filter = st.selectbox(
                "Select Domain",
                ["All"] + sorted(df["Domain"].dropna().unique().tolist())
            )

        else:

            domain_filter = "All"

    with col2:

        status_filter = st.selectbox(
            "Select Status",
            ["All", "Normal", "Anomaly", "Unknown"]
        )

    result_df = df.copy()

    if domain_filter != "All" and "Domain" in result_df.columns:

        result_df = result_df[
            result_df["Domain"] == domain_filter
        ]

    predictions = normalize_predictions(result_df)

    if predictions is not None:

        result_df["Detection Status"] = predictions

        if status_filter != "All":

            result_df = result_df[
                result_df["Detection Status"] == status_filter
            ]

    elif status_filter != "All":

        st.warning(
            "Uploaded dataset does not contain a prediction column. "
            "Actual model inference must be connected."
        )

    st.markdown("### Detection Results")

    st.write(
        f"Showing {len(result_df)} log records."
    )

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Export Detection Results")

    output = result_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Detection Report",
        output,
        file_name="etalogx_detection_report.csv",
        mime="text/csv"
    )

# ==========================================================
# 12. ANALYTICS PAGE
# ==========================================================

elif st.session_state.page == "Analytics":

    page_header(
        "Analytics and Performance",
        "Analyze cross-domain anomaly distribution and model performance."
    )

    predictions = normalize_predictions(df)

    if predictions is None:

        st.warning(
            "No prediction labels available. "
            "Connect the trained model to generate analytics."
        )

    else:

        analysis_df = df.copy()

        analysis_df["Prediction"] = predictions

        st.markdown("### Overall Detection Statistics")

        metrics = analysis_df["Prediction"].value_counts()

        normal_count = metrics.get("Normal", 0)

        anomaly_count = metrics.get("Anomaly", 0)

        total = len(analysis_df)

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "NORMAL EVENTS",
                normal_count,
                "Detected normal records"
            )

        with c2:
            metric_card(
                "ANOMALIES",
                anomaly_count,
                "Detected abnormal records"
            )

        with c3:
            metric_card(
                "DETECTION RATE",
                f"{anomaly_count / total * 100:.2f}%" if total else "0%",
                "Anomaly share"
            )

        st.markdown("---")

        if "Domain" in analysis_df.columns:

            st.markdown("### Domain-wise Anomaly Analysis")

            domain_summary = (
                analysis_df.groupby(
                    ["Domain", "Prediction"]
                ).size().reset_index(name="Count")
            )

            fig = px.bar(
                domain_summary,
                x="Domain",
                y="Count",
                color="Prediction",
                barmode="group",
                color_discrete_map={
                    "Normal": "#10b981",
                    "Anomaly": "#f43f5e",
                    "Unknown": "#64748b"
                }
            )

            fig.update_layout(
                paper_bgcolor="#111a2e",
                plot_bgcolor="#111a2e",
                font_color="#e2e8f0"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        st.markdown("### Prediction Confidence")

        if "Confidence" in analysis_df.columns:

            confidence = pd.to_numeric(
                analysis_df["Confidence"],
                errors="coerce"
            ).dropna()

            if not confidence.empty:

                fig = px.histogram(
                    x=confidence,
                    nbins=15,
                    labels={"x": "Confidence"}
                )

                fig.update_layout(
                    paper_bgcolor="#111a2e",
                    plot_bgcolor="#111a2e",
                    font_color="#e2e8f0"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.info("No valid confidence values.")

        else:

            st.info(
                "Confidence scores will appear after connecting the model."
            )

# ==========================================================
# 13. SETTINGS PAGE
# ==========================================================

elif st.session_state.page == "Settings":

    page_header(
        "System Settings",
        "Manage ETALOG-X dashboard preferences."
    )

    st.markdown("### Application Configuration")

    application_name = st.text_input(
        "Application Name",
        value="ETALOG-X"
    )

    threshold = st.slider(
        "Anomaly Confidence Threshold",
        min_value=0.50,
        max_value=1.00,
        value=0.80,
        step=0.05
    )

    notifications = st.toggle(
        "Enable Anomaly Notifications",
        value=True
    )

    auto_refresh = st.toggle(
        "Enable Automatic Refresh",
        value=False
    )

    refresh_interval = st.selectbox(
        "Refresh Interval",
        ["10 seconds", "30 seconds", "1 minute", "5 minutes"]
    )

    st.markdown("---")

    st.markdown("### Model Settings")

    model_type = st.selectbox(
        "Detection Algorithm",
        [
            "MAML Neural Network",
            "Standard Neural Network",
            "Random Forest",
            "XGBoost"
        ]
    )

    st.markdown("---")

    if st.button("Save Settings", use_container_width=True):

        st.success("Settings saved for this session.")

        st.write({
            "Application": application_name,
            "Threshold": threshold,
            "Notifications": notifications,
            "Auto Refresh": auto_refresh,
            "Refresh Interval": refresh_interval,
            "Model": model_type
        })

    st.markdown("---")

    st.markdown("### About ETALOG-X")

    st.info("""
    ETALOG-X is a proposed cross-domain log anomaly detection
    framework based on Model-Agnostic Meta-Learning (MAML).

    It aims to identify abnormal software log activities
    and adapt to new application domains using limited data.
    """)

# ==========================================================
# 14. FOOTER
# ==========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#64748b;padding:15px;">
        <b>ETALOG-X</b> | Cross-Domain Log Anomaly Detection Using MAML
        <br>
        AI & Machine Learning Research Project
        <br>
        © 2026 ETALOG-X
    </div>
    """,
    unsafe_allow_html=True
)