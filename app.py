import json
import urllib.error
import urllib.request

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="ATHAR | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://127.0.0.1:8000/predict"
THRESHOLD = 0.892


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0B1220;
    color: #E5E7EB;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background-color: #111C2E;
    border-right: 1px solid #24334A;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

.brand {
    font-size: 30px;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: 2px;
}

.brand span {
    color: #2DD4BF;
}

.subtitle {
    color: #8291A8;
    font-size: 13px;
    letter-spacing: 1px;
}

.section-title {
    color: #F1F5F9;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 12px;
}

.metric-card {
    background: linear-gradient(145deg, #17243A, #111C2E);
    border: 1px solid #293A53;
    border-radius: 14px;
    padding: 20px;
    min-height: 120px;
}

.metric-label {
    color: #91A1B8;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #FFFFFF;
    font-size: 27px;
    font-weight: 800;
    margin-top: 10px;
}

.metric-note {
    color: #2DD4BF;
    font-size: 12px;
    margin-top: 5px;
}

.panel {
    background: #111C2E;
    border: 1px solid #293A53;
    border-radius: 14px;
    padding: 22px;
}

.result-safe {
    background: #0D302B;
    border: 1px solid #167C68;
    border-radius: 12px;
    padding: 18px;
    color: #5EEAD4;
}

.result-danger {
    background: #3A1B25;
    border: 1px solid #A83250;
    border-radius: 12px;
    padding: 18px;
    color: #FDA4AF;
}

div[data-testid="stForm"] {
    background: #111C2E;
    border: 1px solid #293A53;
    border-radius: 14px;
    padding: 22px;
}

.stTextInput label,
.stNumberInput label,
.stSelectbox label {
    color: #CBD5E1 !important;
}

div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: #0D9488;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #0F766E;
    color: white;
}

hr {
    border-color: #293A53;
}

footer {
    visibility: hidden;
}

</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown(
        """
    <div style="text-align:center; padding:15px 0 25px;">
        <div style="font-size:45px;">🛡️</div>
        <div class="brand">ATHAR<span>.</span></div>
        <div class="subtitle">FRAUD DETECTION SYSTEM</div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select Page",
        ["Dashboard", "Transaction Analysis"],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### System Status")

    st.success("NVIDIA Kumo Integration")

    st.markdown(
        """
    <div style="color:#91A1B8; font-size:12px;">
        MODEL<br>
        <b style="color:#FFFFFF;">NVIDIA Kumo Tabular</b>
        <br><br>
        DATASET<br>
        <b style="color:#FFFFFF;">PaySim</b>
        <br><br>
        DECISION THRESHOLD<br>
        <b style="color:#2DD4BF;">89.2%</b>
    </div>
    """,
        unsafe_allow_html=True,
    )


# =====================================================
# HEADER
# =====================================================

st.markdown(
    """
    <div style="
        display:flex;
        justify-content:space-between;
        align-items:center;
        flex-wrap:wrap;
        gap:12px;
    ">
        <div>
            <div class="brand">ATHAR<span>.</span></div>
            <div class="subtitle">
                INTELLIGENT BANK TRANSACTION MONITORING
            </div>
        </div>


    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()


# =====================================================
# DASHBOARD PAGE
# =====================================================

if page == "Dashboard":
    st.markdown(
        '<div class="section-title">Dashboard Overview</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="subtitle">AI-powered fraud detection and transaction monitoring</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    cards = [
        ("AI MODEL", "Kumo Tabular", "NVIDIA"),
        ("THRESHOLD", "89.2%", "Decision boundary"),
        ("DATASET", "PaySim", "Financial transactions"),
    ]

    for col, (label, value, note) in zip([c1, c2, c3], cards, strict=False):
        with col:
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-note">{note}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

    st.write("")

    left, right = st.columns([1.2, 1])

    with left:
        st.markdown(
            '<div class="section-title">Transaction Monitoring</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            """
        <div class="panel">
            <h3 style="color:#FFFFFF;">Real-Time Analysis</h3>
            <p style="color:#91A1B8; font-size:13px;">
                Analyze financial transactions using the
                NVIDIA Kumo Tabular prediction service.
            </p>
            <br>
            <div style="color:#2DD4BF; font-size:14px;">
                ● API Integration
            </div>
            <div style="color:#2DD4BF; font-size:14px;">
                ● Fraud Probability Analysis
            </div>
            <div style="color:#2DD4BF; font-size:14px;">
                ● Automated Alert Decision
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            '<div class="section-title">Detection Threshold</div>',
            unsafe_allow_html=True,
        )

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=89.2,
                number={
                    "suffix": "%",
                    "font": {"size": 34, "color": "#FFFFFF"},
                },
                title={
                    "text": "Decision Threshold",
                    "font": {"color": "#A5B4C8", "size": 14},
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "#8291A8",
                    },
                    "bar": {"color": "#2DD4BF"},
                    "bgcolor": "#17243A",
                    "borderwidth": 0,
                    "steps": [
                        {"range": [0, 89.2], "color": "#203047"},
                        {"range": [89.2, 100], "color": "#49303B"},
                    ],
                    "threshold": {
                        "line": {"color": "#FDA4AF", "width": 3},
                        "thickness": 0.8,
                        "value": 89.2,
                    },
                },
            )
        )

        fig.update_layout(
            height=240,
            margin=dict(l=20, r=20, t=45, b=10),
            paper_bgcolor="#111C2E",
            font_color="#FFFFFF",
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown(
        '<div class="section-title">Start Transaction Analysis</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Navigate to Transaction Analysis to submit a transaction and receive a fraud prediction."
    )

    if st.button("Open Transaction Analysis →"):
        st.session_state["open_analysis"] = True
        st.rerun()


# =====================================================
# TRANSACTION ANALYSIS PAGE
# =====================================================

if page == "Transaction Analysis" or st.session_state.get("open_analysis"):
    st.session_state["open_analysis"] = False

    st.markdown(
        '<div class="section-title">Transaction Analysis</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="subtitle">Enter transaction details for AI-powered fraud assessment.</p>',
        unsafe_allow_html=True,
    )

    # -------------------------------------------------
    # INPUT FORM
    # -------------------------------------------------

    with st.form("transaction_form"):
        st.markdown("### Transaction Information")

        col1, col2 = st.columns(2)

        with col1:
            step = st.number_input(
                "Step",
                min_value=1,
                max_value=744,
                value=1,
            )

            transaction_type = st.selectbox(
                "Transaction Type",
                ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
            )

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=9839.64,
                step=100.0,
            )

            oldbalanceOrg = st.number_input(
                "Sender Balance Before",
                min_value=0.0,
                value=170136.0,
            )

        with col2:
            newbalanceOrig = st.number_input(
                "Sender Balance After",
                min_value=0.0,
                value=160296.36,
            )

            oldbalanceDest = st.number_input(
                "Receiver Balance Before",
                min_value=0.0,
                value=0.0,
            )

            newbalanceDest = st.number_input(
                "Receiver Balance After",
                min_value=0.0,
                value=0.0,
            )

        submitted = st.form_submit_button(
            "ANALYZE TRANSACTION",
            use_container_width=True,
        )

    # -------------------------------------------------
    # PREDICTION
    # -------------------------------------------------

    if submitted:
        transaction = {
            "step": int(step),
            "type": transaction_type,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
        }

        try:
            request = urllib.request.Request(
                API_URL,
                data=json.dumps(transaction).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            with (
                st.spinner("NVIDIA Kumo is analyzing the transaction..."),
                urllib.request.urlopen(
                    request,
                    timeout=180,
                ) as response,
            ):
                result = json.loads(response.read().decode("utf-8"))

            probability = result["fraud_probability"]
            percentage = probability * 100

            st.session_state["last_result"] = result

        except urllib.error.HTTPError as error:
            details = error.read().decode(
                "utf-8",
                errors="replace",
            )

            st.error(f"API Error ({error.code}): {details}")

        except urllib.error.URLError:
            st.error("Cannot connect to FastAPI. Make sure the API is running on port 8000.")

        except Exception as error:
            st.error(f"Unexpected error: {error}")

    # -------------------------------------------------
    # DISPLAY RESULT
    # -------------------------------------------------

    result = st.session_state.get("last_result")

    if result:
        st.divider()

        st.markdown(
            '<div class="section-title">Prediction Results</div>',
            unsafe_allow_html=True,
        )

        probability = result["fraud_probability"]
        percentage = probability * 100
        is_fraud = result["is_fraud"]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-label">FRAUD PROBABILITY</div>
                <div class="metric-value">{percentage:.4f}%</div>
                <div class="metric-note">AI Prediction Score</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with c2:
            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-label">DECISION THRESHOLD</div>
                <div class="metric-value">{result["threshold"] * 100:.1f}%</div>
                <div class="metric-note">Alert Boundary</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        with c3:
            prediction_color = "#FDA4AF" if is_fraud else "#5EEAD4"
            prediction_text = "FRAUD" if is_fraud else "LEGITIMATE"

            st.markdown(
                f"""
            <div class="metric-card">
                <div class="metric-label">PREDICTION</div>
                <div class="metric-value" style="color:{prediction_color};">
                    {prediction_text}
                </div>
                <div class="metric-note">Kumo Classification</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        st.write("")

        # Gauge
        left, right = st.columns([1, 1])

        with left:
            st.markdown(
                '<div class="section-title">Fraud Risk Score</div>',
                unsafe_allow_html=True,
            )

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=percentage,
                    number={
                        "suffix": "%",
                        "font": {"size": 38, "color": "#FFFFFF"},
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickcolor": "#8291A8",
                        },
                        "bar": {"color": "#F87171" if is_fraud else "#2DD4BF"},
                        "bgcolor": "#17243A",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 89.2], "color": "#203047"},
                            {"range": [89.2, 100], "color": "#49303B"},
                        ],
                        "threshold": {
                            "line": {"color": "#FDA4AF", "width": 3},
                            "thickness": 0.8,
                            "value": result["threshold"] * 100,
                        },
                    },
                )
            )

            gauge.update_layout(
                height=290,
                margin=dict(l=25, r=25, t=30, b=15),
                paper_bgcolor="#111C2E",
                font_color="#FFFFFF",
            )

            st.plotly_chart(gauge, use_container_width=True)

        with right:
            st.markdown(
                '<div class="section-title">Balance Analysis</div>',
                unsafe_allow_html=True,
            )

            balance_df = pd.DataFrame(
                {
                    "Account": ["Sender", "Sender", "Receiver", "Receiver"],
                    "Stage": ["Before", "After", "Before", "After"],
                    "Balance": [
                        oldbalanceOrg,
                        newbalanceOrig,
                        oldbalanceDest,
                        newbalanceDest,
                    ],
                }
            )

            fig = px.bar(
                balance_df,
                x="Account",
                y="Balance",
                color="Stage",
                barmode="group",
                color_discrete_map={
                    "Before": "#64748B",
                    "After": "#2DD4BF",
                },
            )

            fig.update_layout(
                height=290,
                paper_bgcolor="#111C2E",
                plot_bgcolor="#111C2E",
                font_color="#CBD5E1",
                margin=dict(l=10, r=10, t=20, b=10),
                legend_title_text="",
                yaxis_title="Balance",
                xaxis_title="",
            )

            fig.update_xaxes(gridcolor="#293A53")
            fig.update_yaxes(gridcolor="#293A53")

            st.plotly_chart(fig, use_container_width=True)

        # Alert
        if is_fraud:
            st.markdown(
                """
            <div class="result-danger">
                <h3>⚠️ FRAUD DETECTED</h3>
                <p>
                    This transaction exceeded the decision threshold.
                    An alert has been triggered.
                </p>
            </div>
            """,
                unsafe_allow_html=True,
            )

        else:
            st.markdown(
                """
            <div class="result-safe">
                <h3>✓ LEGITIMATE TRANSACTION</h3>
                <p>
                    This transaction is below the decision threshold.
                    No alert has been triggered.
                </p>
            </div>
            """,
                unsafe_allow_html=True,
            )

        if result.get("explanation"):
            source = "AI-written" if result.get("explanation_source") == "llm" else "Template-based"
            st.markdown("**Why it was flagged**")
            st.info(result["explanation"])
            st.caption(f"{source} summary. Draft for the analyst to review before any action.")

        st.write("")

        with st.expander("Transaction Details"):
            st.json(result["transaction"])

        with st.expander("Full API Response"):
            st.json(result)

        st.caption(f"Prediction Model: {result['model']}")
