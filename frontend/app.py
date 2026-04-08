"""
frontend/app.py — Streamlit UI for Customer Churn Prediction.

Run:
    streamlit run frontend/app.py
"""

import os
import logging

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import requests
import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE = os.getenv("CHURN_API_URL", "http://localhost:8000")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def call_predict(payload: dict) -> dict | None:
    try:
        resp = requests.post(f"{API_BASE}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot connect to the backend API. Make sure it is running:\n\n"
            "`uvicorn backend.main:app --reload --port 8000`"
        )
    except requests.exceptions.HTTPError as e:
        st.error(f"API error: {e.response.json().get('detail', str(e))}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")
    return None


def call_health() -> dict | None:
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        return resp.json()
    except Exception:
        return None


def risk_color(risk: str) -> str:
    return {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(risk, "⚪")


def load_feature_importance() -> pd.DataFrame | None:
    path = os.path.join(MODELS_DIR, "feature_importance.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def load_model_comparison() -> pd.DataFrame | None:
    path = os.path.join(MODELS_DIR, "model_comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def make_prob_distribution_chart(df: pd.DataFrame, title: str) -> go.Figure:
    """Churn-probability histogram with risk-zone bands and threshold lines."""
    fig = go.Figure()

    # Risk zone background bands
    zone_shapes = [
        dict(type="rect", x0=0, x1=0.4, y0=0, y1=1, yref="paper",
             fillcolor="rgba(46,204,113,0.10)", line_width=0, layer="below"),
        dict(type="rect", x0=0.4, x1=0.7, y0=0, y1=1, yref="paper",
             fillcolor="rgba(243,156,18,0.10)", line_width=0, layer="below"),
        dict(type="rect", x0=0.7, x1=1.0, y0=0, y1=1, yref="paper",
             fillcolor="rgba(231,76,60,0.10)", line_width=0, layer="below"),
    ]

    # Threshold lines
    threshold_lines = [
        dict(type="line", x0=0.4, x1=0.4, y0=0, y1=1, yref="paper",
             line=dict(color="#f39c12", width=1.5, dash="dash")),
        dict(type="line", x0=0.7, x1=0.7, y0=0, y1=1, yref="paper",
             line=dict(color="#e74c3c", width=1.5, dash="dash")),
    ]

    probs = df["churn_probability"].values
    fig.add_trace(go.Histogram(
        x=probs,
        nbinsx=25,
        marker=dict(
            color=probs,
            colorscale=[
                [0.0, "#2ecc71"],
                [0.4, "#f1c40f"],
                [0.7, "#e74c3c"],
                [1.0, "#c0392b"],
            ],
            cmin=0, cmax=1,
            line=dict(color="white", width=0.4),
        ),
        opacity=0.85,
        hovertemplate="Probability: %{x:.0%}<br>Count: %{y}<extra></extra>",
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        xaxis=dict(
            title="Churn Probability",
            range=[0, 1],
            tickformat=".0%",
            tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ),
        yaxis=dict(title="Number of Customers"),
        shapes=zone_shapes + threshold_lines,
        annotations=[
            dict(x=0.2, y=1.05, yref="paper", text="Low Risk", showarrow=False,
                 font=dict(color="green", size=11), xanchor="center"),
            dict(x=0.55, y=1.05, yref="paper", text="Medium Risk", showarrow=False,
                 font=dict(color="darkorange", size=11), xanchor="center"),
            dict(x=0.85, y=1.05, yref="paper", text="High Risk", showarrow=False,
                 font=dict(color="red", size=11), xanchor="center"),
        ],
        height=380,
        margin=dict(t=70, b=40, l=50, r=20),
        bargap=0.05,
    )
    return fig


def make_risk_pie(df: pd.DataFrame, title: str) -> go.Figure:
    risk_counts = df["risk_level"].value_counts().reset_index()
    risk_counts.columns = ["risk_level", "count"]
    order = ["Low", "Medium", "High"]
    risk_counts["risk_level"] = pd.Categorical(
        risk_counts["risk_level"], categories=order, ordered=True
    )
    risk_counts = risk_counts.sort_values("risk_level")

    fig = go.Figure(go.Pie(
        labels=risk_counts["risk_level"],
        values=risk_counts["count"],
        hole=0.52,
        marker=dict(
            colors=["#2ecc71", "#f39c12", "#e74c3c"],
            line=dict(color="white", width=2),
        ),
        textinfo="label+percent",
        hovertemplate="%{label}: %{value} customers (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        height=380,
        margin=dict(t=60, b=20, l=20, r=20),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    st.sidebar.title("📉 Churn Predictor")
    st.sidebar.markdown("---")

    health = call_health()
    if health:
        status_icon = "✅" if health["model_loaded"] else "⚠️"
        st.sidebar.success(f"{status_icon} API Online")
        col_a, col_b = st.sidebar.columns(2)
        col_a.metric("Model", health.get("model_name", "—"))
        col_b.metric("ROC-AUC", f"{health.get('model_auc', 0):.4f}")
    else:
        st.sidebar.error("❌ API Offline")
        st.sidebar.caption("Start backend:\n`uvicorn backend.main:app --reload --port 8000`")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Risk Thresholds**\n\n"
        "🟢 Low — < 40%\n\n"
        "🟡 Medium — 40–70%\n\n"
        "🔴 High — > 70%"
    )


# ---------------------------------------------------------------------------
# Tab 1 — Single customer prediction
# ---------------------------------------------------------------------------

def render_prediction_tab() -> None:
    st.header("🔍 Single Customer Prediction")
    st.markdown("Fill in the customer details below and click **Predict**.")

    with st.form("customer_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["Yes", "No"])

        with col2:
            st.subheader("Services")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

        with col3:
            st.subheader("Account & Billing")
            tenure = st.slider("Tenure (months)", 0, 72, 12)
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)",
            ])
            monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0, step=0.5)
            total_charges = st.number_input(
                "Total Charges ($)", 0.0, 10000.0,
                float(tenure * monthly_charges), step=1.0,
            )

        submitted = st.form_submit_button("🚀 Predict Churn", use_container_width=True)

    if submitted:
        payload = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
        result = call_predict(payload)
        if result:
            _render_prediction_result(result, payload)


def _render_prediction_result(result: dict, payload: dict) -> None:
    prob = result["churn_probability"]
    risk = result["risk_level"]
    churn = result["churn_prediction"]

    st.markdown("---")
    st.subheader("Prediction Result")

    c1, c2, c3 = st.columns(3)
    c1.metric("Churn Prediction", "YES 🚨" if churn else "NO ✅")
    c2.metric("Churn Probability", f"{prob * 100:.1f}%")
    c3.metric("Risk Level", f"{risk_color(risk)} {risk}")

    # Gauge
    bar_color = "#e74c3c" if prob >= 0.7 else ("#f39c12" if prob >= 0.4 else "#2ecc71")
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob * 100,
        number=dict(suffix="%"),
        title=dict(text="Churn Probability (%)"),
        delta=dict(reference=50),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color=bar_color),
            steps=[
                dict(range=[0, 40], color="#d4edda"),
                dict(range=[40, 70], color="#fff3cd"),
                dict(range=[70, 100], color="#f8d7da"),
            ],
            threshold=dict(line=dict(color="red", width=4), value=70),
        ),
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    # Retention tips
    st.subheader("💡 Retention Recommendations")
    tips = []
    if payload.get("Contract") == "Month-to-month":
        tips.append("Offer a discounted long-term contract (1 or 2 year)")
    if payload.get("InternetService") == "Fiber optic" and payload.get("OnlineSecurity") == "No":
        tips.append("Bundle Online Security to increase service stickiness")
    if payload.get("TechSupport") == "No":
        tips.append("Offer a complimentary Tech Support trial")
    if payload.get("tenure", 0) < 12:
        tips.append("Assign a dedicated onboarding specialist for this new customer")
    if payload.get("PaymentMethod") == "Electronic check":
        tips.append("Offer a discount for switching to automatic payment")
    if not tips:
        tips.append("Customer appears satisfied — maintain current service quality")

    for tip in tips:
        st.markdown(f"- {tip}")


# ---------------------------------------------------------------------------
# Tab 2 — Model Insights
# ---------------------------------------------------------------------------

def render_insights_tab() -> None:
    st.header("📊 Model Insights")

    comp_df = load_model_comparison()
    fi_df = load_feature_importance()

    if comp_df is None and fi_df is None:
        st.info("Train the model first (`python train.py`) to see insights.")
        return

    # Model comparison table
    if comp_df is not None:
        st.subheader("Model Comparison")
        fmt_cols = {c: "{:.4f}" for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]
                    if c in comp_df.columns}
        st.dataframe(
            comp_df.style
                .format(fmt_cols)
                .highlight_max(subset=list(fmt_cols), color="#d4edda"),
            use_container_width=True,
        )

    col1, col2 = st.columns(2)

    with col1:
        if fi_df is not None:
            st.subheader("Feature Importance")
            top_fi = fi_df.head(15).sort_values("importance")
            fig = go.Figure(go.Bar(
                x=top_fi["importance"],
                y=top_fi["feature"],
                orientation="h",
                marker=dict(
                    color=top_fi["importance"],
                    colorscale="Blues",
                    line=dict(width=0),
                ),
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            ))
            fig.update_layout(
                title="Top 15 Features by Importance",
                xaxis_title="Importance Score",
                height=500,
                margin=dict(t=50, b=30, l=160, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if comp_df is not None:
            st.subheader("Metrics Comparison")
            metric_cols = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]
                           if c in comp_df.columns]
            colors = ["#636efa", "#ef553b", "#00cc96"]
            fig = go.Figure()
            for i, row in comp_df.iterrows():
                fig.add_trace(go.Bar(
                    name=row["model"],
                    x=metric_cols,
                    y=[row[c] for c in metric_cols],
                    marker_color=colors[i % len(colors)],
                    hovertemplate="%{x}: %{y:.4f}<extra>" + row["model"] + "</extra>",
                ))
            fig.update_layout(
                barmode="group",
                title="All Models — All Metrics",
                xaxis=dict(
                    ticktext=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                    tickvals=metric_cols,
                ),
                yaxis=dict(range=[0, 1.05]),
                height=500,
                margin=dict(t=50, b=30, l=50, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 3 — Customer Risk Dashboard
# ---------------------------------------------------------------------------

def render_dashboard_tab() -> None:
    st.header("🎯 Customer Risk Dashboard")
    st.markdown(
        "Upload a CSV/Excel with multiple customers to score them all at once "
        "and identify your highest-risk accounts."
    )

    uploaded = st.file_uploader(
        "Upload customer data (CSV or Excel — same columns as training data)",
        type=["csv", "xlsx"],
    )

    if uploaded is None:
        _render_demo_dashboard()
        return

    try:
        df = pd.read_excel(uploaded) if uploaded.name.endswith(".xlsx") else pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return

    st.success(f"Loaded {len(df):,} customers")

    with st.spinner("Scoring customers…"):
        results = []
        for _, row in df.iterrows():
            payload = row.drop(labels=["customerID", "Churn"], errors="ignore").to_dict()
            for k in ["tenure", "SeniorCitizen"]:
                if k in payload:
                    try:
                        payload[k] = int(float(payload[k]))
                    except (ValueError, TypeError):
                        pass
            for k in ["MonthlyCharges", "TotalCharges"]:
                if k in payload:
                    try:
                        payload[k] = float(payload[k])
                    except (ValueError, TypeError):
                        pass
            result = call_predict(payload)
            if result:
                results.append({
                    "customerID": row.get("customerID", len(results)),
                    "churn_probability": result["churn_probability"],
                    "risk_level": result["risk_level"],
                    "churn_prediction": result["churn_prediction"],
                })
            else:
                break

    if not results:
        return

    _render_scored_dashboard(pd.DataFrame(results), demo=False)


def _render_scored_dashboard(scored_df: pd.DataFrame, demo: bool) -> None:
    suffix = " (Demo)" if demo else ""

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Total Customers{suffix}", f"{len(scored_df):,}")
    c2.metric("Predicted Churners", int(scored_df["churn_prediction"].sum()))
    c3.metric("High Risk", int((scored_df["risk_level"] == "High").sum()))
    c4.metric("Avg Churn Prob", f"{scored_df['churn_probability'].mean() * 100:.1f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            make_prob_distribution_chart(scored_df, f"Churn Probability Distribution{suffix}"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            make_risk_pie(scored_df, f"Risk Level Breakdown{suffix}"),
            use_container_width=True,
        )

    st.subheader("🔴 Top At-Risk Customers")
    top_risk = scored_df.sort_values("churn_probability", ascending=False).head(20)
    st.dataframe(
        top_risk.style.background_gradient(subset=["churn_probability"], cmap="Reds"),
        use_container_width=True,
    )

    if not demo:
        csv_data = scored_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download All Predictions (CSV)",
            data=csv_data,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )


def _render_demo_dashboard() -> None:
    st.info("Demo dashboard — upload a customer CSV above to score real data.")

    np.random.seed(42)
    n = 300
    probs = np.clip(np.random.beta(2, 5, n), 0, 1)
    demo = pd.DataFrame({
        "customerID": [f"CUST{i:04d}" for i in range(n)],
        "churn_probability": probs,
        "risk_level": np.where(probs >= 0.7, "High", np.where(probs >= 0.4, "Medium", "Low")),
        "churn_prediction": (probs >= 0.5).astype(int),
    })

    _render_scored_dashboard(demo, demo=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    render_sidebar()

    st.title("📉 Customer Churn Prediction System")
    st.markdown(
        "An end-to-end ML application to predict telecom customer churn "
        "and support retention decisions."
    )

    tab1, tab2, tab3 = st.tabs([
        "🔍 Predict Single Customer",
        "📊 Model Insights",
        "🎯 Risk Dashboard",
    ])

    with tab1:
        render_prediction_tab()
    with tab2:
        render_insights_tab()
    with tab3:
        render_dashboard_tab()


if __name__ == "__main__":
    main()
