from pathlib import Path
from datetime import datetime
from html import escape
import json
import os
import re
import warnings

import joblib
import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None
    dict_row = None

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report,
    )
except ImportError:
    train_test_split = None
    accuracy_score = precision_score = recall_score = f1_score = None
    confusion_matrix = classification_report = None

try:
    import plotly.express as px
except ImportError:
    px = None

# Keep sklearn version warnings visible: they can matter when loading saved artifacts.
warnings.filterwarnings("default", category=UserWarning)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Credit Score Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CLEANED_DATA_PATH = BASE_DIR / "data" / "cleaned" / "credit_score_cleaned.csv"
IMPORTANCE_PATH = BASE_DIR / "model_feature_importance.csv"
HISTORY_PATH = BASE_DIR / "data" / "prediction_history.csv"

# PostgreSQL configuration. Credentials are read from the project's .env file.
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

POSTGRES_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost").strip(),
    "port": int(os.getenv("POSTGRES_PORT", "5432")),
    "dbname": os.getenv("POSTGRES_DB", "ai_ml_analytics").strip(),
    "user": os.getenv("POSTGRES_USER", "postgres").strip(),
    "password": os.getenv("POSTGRES_PASSWORD", ""),
}
POSTGRES_ERROR = None
POSTGRES_CONNECTED = False


def get_db_connection():
    """Open a PostgreSQL connection using environment variables."""
    if psycopg is None:
        raise RuntimeError("PostgreSQL dependency is missing. Install it with: python -m pip install psycopg[binary]")
    if not POSTGRES_CONFIG["password"]:
        raise RuntimeError("POSTGRES_PASSWORD was not found in the project's .env file.")
    return psycopg.connect(**POSTGRES_CONFIG, row_factory=dict_row, connect_timeout=8)


def initialise_prediction_history_table():
    """Create/extend the prediction-history table without removing existing records."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS prediction_history (
                    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    customer_id VARCHAR(100),
                    predicted_credit_score VARCHAR(50),
                    actual_credit_score VARCHAR(50),
                    model_name VARCHAR(100) DEFAULT 'Random Forest Classifier',
                    prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    top_probability DOUBLE PRECISION,
                    input_profile_json TEXT,
                    class_probabilities_json TEXT
                )
            """)
            cur.execute("ALTER TABLE prediction_history ADD COLUMN IF NOT EXISTS top_probability DOUBLE PRECISION")
            cur.execute("ALTER TABLE prediction_history ADD COLUMN IF NOT EXISTS input_profile_json TEXT")
            cur.execute("ALTER TABLE prediction_history ADD COLUMN IF NOT EXISTS class_probabilities_json TEXT")
        conn.commit()


try:
    initialise_prediction_history_table()
    POSTGRES_CONNECTED = True
except Exception as exc:
    POSTGRES_ERROR = str(exc)

# THEME
# --------------------------------------------------
st.markdown(
    """
    <style>
    :root { --navy:#071827; --navy-2:#0b2436; --panel:#102d40; --teal:#2dd4bf; --teal-2:#14b8a6; --muted:#9bb3c2; }
    .stApp {
        background: radial-gradient(circle at 8% 0%, rgba(20,184,166,.14), transparent 28%),
                    radial-gradient(circle at 95% 5%, rgba(45,212,191,.08), transparent 24%), #071827;
        color: #e7f2f5;
    }
    [data-testid="stSidebar"] { background: linear-gradient(180deg,#081b2b 0%,#0b2638 100%); border-right:1px solid rgba(45,212,191,.18); }
    [data-testid="stHeader"] { background:rgba(7,24,39,.84); }
    h1,h2,h3 { color:#f0fbff !important; letter-spacing:-.025em; }
    p, label, [data-testid="stMarkdownContainer"] { color:#c7d9e2; }
    [data-testid="stMetric"] { background:linear-gradient(145deg,rgba(16,45,64,.98),rgba(9,33,49,.98)); border:1px solid rgba(45,212,191,.18); border-radius:16px; padding:16px 18px; box-shadow:0 10px 28px rgba(0,0,0,.15); }
    [data-testid="stMetricLabel"] { color:#9bb3c2 !important; }
    [data-testid="stMetricValue"] { color:#f0fbff !important; }
    [data-testid="stMetricDelta"] { color:#5eead4 !important; }
    div[data-testid="stForm"] { border:1px solid rgba(45,212,191,.2); border-radius:18px; padding:1.25rem; background:rgba(11,36,54,.68); }
    div[data-testid="stDataFrame"] { border:1px solid rgba(45,212,191,.15); border-radius:12px; overflow:hidden; }
    div.stButton > button, div.stDownloadButton > button, button[kind="primary"] { border-radius:10px; border:1px solid rgba(45,212,191,.35); font-weight:650; }
    div.stButton > button:hover, div.stDownloadButton > button:hover { border-color:#2dd4bf; color:#5eead4; }
    [data-baseweb="tab-list"] { gap:8px; }
    [data-baseweb="tab"] { background:#0d2a3c; border-radius:10px 10px 0 0; }
    .hero { padding:1.7rem 1.8rem; border-radius:22px; background:linear-gradient(115deg,rgba(13,87,91,.6),rgba(11,36,54,.92) 58%,rgba(16,45,64,.92)); border:1px solid rgba(45,212,191,.26); margin-bottom:1.1rem; box-shadow:0 16px 40px rgba(0,0,0,.12); }
    .eyebrow { color:#5eead4; font-size:.76rem; font-weight:800; text-transform:uppercase; letter-spacing:.15em; }
    .hero-title { color:#f0fbff; font-size:2.25rem; font-weight:850; margin:.25rem 0; letter-spacing:-.04em; }
    .hero-copy { color:#bdd2dc; margin:0; max-width:850px; }
    .section-kicker { color:#5eead4; font-size:.72rem; font-weight:800; text-transform:uppercase; letter-spacing:.13em; }
    .small-note { color:#9bb3c2; font-size:.82rem; }
    .result-card { border-radius:18px; padding:24px; background:linear-gradient(145deg,#102d40,#0b2436); box-shadow:0 12px 32px rgba(0,0,0,.18); }
    .sidebar-brand { color:#f0fbff; font-weight:850; font-size:1.25rem; letter-spacing:-.03em; }
    .sidebar-subtitle { color:#8faab9; font-size:.78rem; }
    hr { border-color:rgba(45,212,191,.16) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# LOAD MODEL ARTIFACTS AND DATA
# --------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(ARTIFACTS_DIR / "credit_score_random_forest.pkl")
    preprocessor = joblib.load(ARTIFACTS_DIR / "credit_score_preprocessor.pkl")
    label_encoder = joblib.load(ARTIFACTS_DIR / "credit_score_label_encoder.pkl")
    return model, preprocessor, label_encoder


@st.cache_data
def load_dataset(path_string: str):
    path = Path(path_string)
    if not path.exists():
        return None
    return pd.read_csv(path, low_memory=False)


try:
    model, preprocessor, label_encoder = load_artifacts()
except Exception as exc:
    st.error(f"Could not load the saved model artifacts: {exc}")
    st.info("Check that the three expected .pkl files exist inside the artifacts folder.")
    st.stop()

dataset = load_dataset(str(CLEANED_DATA_PATH))

# --------------------------------------------------
# HELPERS
# --------------------------------------------------
def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def get_category_options(column, fallback):
    if dataset is not None and column in dataset.columns:
        values = dataset[column].dropna().astype(str).str.strip()
        values = [v for v in values.unique().tolist() if v and v.lower() != "nan"]
        if values:
            return sorted(values)
    return fallback


def make_feature_importance():
    if not hasattr(model, "feature_importances_"):
        return None
    try:
        names = preprocessor.get_feature_names_out()
    except Exception:
        names = [f"Transformed feature {i + 1}" for i in range(len(model.feature_importances_))]
    if len(names) != len(model.feature_importances_):
        names = [f"Transformed feature {i + 1}" for i in range(len(model.feature_importances_))]
    return pd.DataFrame(
        {"Feature": names, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=False)


# High-contrast category palette used consistently across cards and charts.
CATEGORY_COLORS = {
    "Good": "#00E676",       # dark green
    "Standard": "#FFC400",   # vivid amber
    "Bad": "#FF1744",        # dark red (also used for Poor)
    "Poor": "#FF1744",
    "Missing": "#9E9E9E",
}


def score_color(score):
    return CATEGORY_COLORS.get(str(score), "#E5E7EB")


def build_credit_improvement_plan(prediction, values):
    """Create educational, input-aware actions for the predicted credit category."""
    category = str(prediction).strip().lower()
    tips = []

    # Actions are based on the profile supplied to the model, not a promise of a future score.
    if values.get("Delay_from_due_date", 0) > 0 or values.get("Num_of_Delayed_Payment", 0) > 0:
        tips.append((
            "Payment history",
            "Your profile shows delayed payments. Pay every bill by its due date, set reminders or automatic payments, and contact the lender promptly if you cannot pay on time."
        ))
    else:
        tips.append((
            "Keep payments on time",
            "Continue paying every bill by its due date. Payment reminders or automatic payments can help maintain a consistent record."
        ))

    utilization = float(values.get("Credit_Utilization_Ratio", 0) or 0)
    if utilization > 30:
        tips.append((
            "Lower credit utilization",
            f"Your reported utilization is {utilization:.1f}%. As a general guideline, work toward keeping revolving credit utilization below 30%, and lower if practical. Pay down balances and avoid maxing out cards."
        ))
    else:
        tips.append((
            "Maintain low utilization",
            f"Your reported utilization is {utilization:.1f}%. Keep balances comfortably below credit limits and pay down statement balances where possible."
        ))

    annual_income = float(values.get("Annual_Income", 0) or 0)
    debt = float(values.get("Outstanding_Debt", 0) or 0)
    if annual_income > 0 and debt / annual_income > 0.3:
        tips.append((
            "Reduce outstanding debt",
            "Your outstanding debt is high relative to the annual income entered. Consider a realistic repayment budget, prioritise expensive debt, and avoid taking on new borrowing until your payments are manageable."
        ))
    else:
        tips.append((
            "Keep debt manageable",
            "Track your debt against your income, follow a repayment budget, and avoid borrowing more than you can comfortably repay."
        ))

    if values.get("Num_Credit_Inquiries", 0) >= 4:
        tips.append((
            "Limit new credit applications",
            "Your profile shows several credit inquiries. Apply for new credit only when needed and compare options before submitting applications."
        ))
    if str(values.get("Payment_of_Min_Amount", "")).strip().lower() in {"yes", "true", "1"}:
        tips.append((
            "Pay more than the minimum when possible",
            "The profile indicates minimum-only payments. Paying more than the minimum—and ideally the statement balance when affordable—can reduce interest costs and help control debt."
        ))
    if values.get("Num_of_Loan", 0) >= 4:
        tips.append((
            "Avoid unnecessary new loans",
            "Review your existing loan commitments before borrowing again. Focus on paying current obligations on schedule rather than opening accounts just to change your credit mix."
        ))
    if values.get("Credit_History_Months", 0) < 60:
        tips.append((
            "Build a consistent credit history",
            "Credit history takes time. Keep suitable accounts in good standing, use credit responsibly, and avoid opening or closing accounts solely to chase a quick change."
        ))

    if category in {"bad", "poor"}:
        heading = "Priority plan: work toward Standard, then Good"
        intro = "Start with payment consistency, lower balances, and manageable debt. Improve one habit at a time and review your profile regularly."
    elif category == "standard":
        heading = "Improvement plan: work toward Good"
        intro = "Your result is Standard. Focus on consistency and the profile areas below that need attention; progress takes time and is not guaranteed."
    elif category == "good":
        heading = "Maintenance plan: keep your Good profile healthy"
        intro = "Your result is Good. Maintain the habits below, monitor your credit reports, and avoid unnecessary borrowing."
    else:
        heading = "Credit profile action plan"
        intro = "Use these general actions to strengthen your financial profile."

    return heading, intro, tips


def render_bar_chart(data, *, x=None, y=None, color=None, title=None, horizontal=False):
    """Render an interactive Plotly chart when available, with a Streamlit fallback."""
    if px is not None and x and y:
        if horizontal:
            fig = px.bar(data, x=x, y=y, color=color, title=title, orientation="h",
                         color_discrete_sequence=["#2dd4bf", "#60a5fa", "#fbbf24", "#fb7185"])
        else:
            fig = px.bar(data, x=x, y=y, color=color, title=title,
                         color_discrete_sequence=["#2dd4bf", "#60a5fa", "#fbbf24", "#fb7185"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                          plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef",
                          margin=dict(l=12, r=12, t=50, b=12), title_font_size=16,
                          legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(data.set_index(x)[y] if x and y else data)


def load_prediction_history():
    """Load prediction history from PostgreSQL in the column format used by the UI."""
    if not POSTGRES_CONNECTED:
        if POSTGRES_ERROR:
            st.warning(f"PostgreSQL history is unavailable: {POSTGRES_ERROR}")
        return pd.DataFrame()
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT prediction_id,
                           customer_id AS "Customer ID",
                           predicted_credit_score AS "Predicted Credit Score",
                           actual_credit_score AS "Actual Credit Score",
                           model_name AS "Model Name",
                           prediction_date AS "Generated At",
                           top_probability AS "Top Probability",
                           input_profile_json AS "Input Profile JSON",
                           class_probabilities_json AS "Class Probabilities JSON"
                    FROM prediction_history
                    ORDER BY prediction_date ASC NULLS FIRST, prediction_id ASC
                """)
                rows = cur.fetchall()
        return pd.DataFrame(rows)
    except Exception as exc:
        st.warning(f"Prediction history could not be read from PostgreSQL: {exc}")
        return pd.DataFrame()


def save_prediction_history(prediction, input_df, probability_df, generated_at, customer_id=""):
    """Save a prediction and its submitted profile to PostgreSQL."""
    profile = {str(row): value for row, value in input_df.iloc[0].items()}
    probabilities = {}
    confidence = None
    if probability_df is not None and not probability_df.empty:
        probabilities = {
            str(row["Credit Score"]): float(row["Probability"])
            for _, row in probability_df.iterrows()
        }
        confidence = max(probabilities.values()) if probabilities else None

    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO prediction_history
                        (customer_id, predicted_credit_score, model_name, prediction_date,
                         top_probability, input_profile_json, class_probabilities_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                """, (
                    str(customer_id).strip(),
                    str(prediction),
                    "Random Forest Classifier",
                    datetime.fromisoformat(generated_at),
                    confidence,
                    json.dumps(profile, ensure_ascii=False, default=str),
                    json.dumps(probabilities, ensure_ascii=False),
                ))
        st.session_state["last_history_storage"] = "PostgreSQL"
        return True
    except Exception as exc:
        st.session_state["last_history_storage"] = "PostgreSQL save failed"
        st.error(f"Could not save prediction to PostgreSQL: {exc}")
        return False


def build_html_report(prediction, input_df, probability_df):
    """Build a self-contained, downloadable HTML summary for the latest prediction."""
    generated_at = datetime.now().strftime("%d %b %Y, %I:%M %p")
    input_table = input_df.to_html(index=False, border=0, classes="data-table")
    probability_table = probability_df.to_html(index=False, border=0, classes="data-table", formatters={"Probability": lambda v: f"{v:.2%}"}) if probability_df is not None else "<p>Class probabilities are unavailable for this model.</p>"
    accent = score_color(prediction)
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Credit Prediction Report</title>
    <style>body{{font-family:Arial,sans-serif;background:#f3f7f8;color:#173042;margin:0;padding:32px}}.wrap{{max-width:900px;margin:auto;background:white;padding:32px;border-radius:18px;box-shadow:0 8px 32px #0b24361a}}.brand{{color:#0f766e;font-weight:800;letter-spacing:2px;font-size:12px}}h1{{margin-bottom:4px}}.muted{{color:#617985}}.score{{margin:24px 0;padding:22px;border-radius:14px;background:#f0fdfa;border-left:5px solid {accent}}}.score strong{{font-size:30px;color:{accent}}}h2{{margin-top:28px;color:#0b3545}}table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:9px 10px;border-bottom:1px solid #e3ecef;text-align:left;word-break:break-word}}th{{background:#e9f7f5}}.disclaimer{{margin-top:26px;padding:14px;background:#fff7ed;border-radius:10px;color:#7c4a16;font-size:12px}}footer{{margin-top:28px;font-size:12px;color:#7a909b}}</style></head><body><main class="wrap"><div class="brand">CREDIT INTELLIGENCE</div><h1>Credit Score Prediction Report</h1><p class="muted">Generated {escape(generated_at)}</p><section class="score"><div>Predicted category</div><strong>{escape(str(prediction))}</strong></section><h2>Model-estimated class probabilities</h2>{probability_table}<h2>Submitted profile</h2>{input_table}<div class="disclaimer">Educational estimate only. This is not a credit bureau score, financial advice, or a lending decision. Model probabilities may not be calibrated.</div><footer>Generated by Credit Score Prediction and Analytics System.</footer></main></body></html>'''



# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">◈ CREDIT INTELLIGENCE</div><div class="sidebar-subtitle">Credit Score Prediction & Analytics</div>', unsafe_allow_html=True)
    st.divider()
    page = st.radio(
             "Navigation",
                [
                "Dashboard",
                "Predict Credit Score",
                "Prediction History",
                "Customer Credit Profile",
                "Model Insights",
                "About",
                ],)
    st.divider()
    st.caption("MODEL")
    st.write("Random Forest Classifier")
    st.caption("Saved model artifacts are loaded as-is; this app does not retrain or overwrite them.")
    if POSTGRES_CONNECTED:
        st.success("PostgreSQL: Connected")
    else:
        st.warning("PostgreSQL: Not connected")
        if POSTGRES_ERROR:
            st.caption(POSTGRES_ERROR)
    st.divider()
    if dataset is not None:
        st.caption(f"Analytics data: {len(dataset):,} rows")
    else:
        st.caption("Analytics dataset not found")

# --------------------------------------------------
# ADVANCED ANALYTICS DASHBOARD
# --------------------------------------------------
if page == "Dashboard":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">Financial intelligence · Overview</div>
            <div class="hero-title">Credit Score Analytics</div>
            <p class="hero-copy">Explore the cleaned dataset and predictions saved by this app. Dataset statistics and model-generated predictions are shown separately.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Prediction history is read-only here. This dashboard never edits or clears it.
    history = load_prediction_history()
    history_count = len(history)
    if not history.empty and "Generated At" in history.columns:
        history_dates = pd.to_datetime(history["Generated At"], errors="coerce")
        latest_prediction = history_dates.max()
        latest_text = latest_prediction.strftime("%d %b %Y") if pd.notna(latest_prediction) else "—"
    else:
        latest_text = "—"

    if dataset is None:
        st.warning(f"Dataset not found at: {CLEANED_DATA_PATH}")
        st.info("Prediction can still work. Add the cleaned dataset CSV to enable dataset analytics.")
    else:
        rows, cols = dataset.shape
        missing_cells = int(dataset.isna().sum().sum())
        missing_pct = missing_cells / max(rows * cols, 1) * 100
        duplicate_rows = int(dataset.duplicated().sum())

        # Filters are applied to a copy for analysis; the source CSV is never changed.
        st.subheader("Explore the dataset")
        st.caption("Use the filters to narrow the records. All charts, summary cards, preview and export update together.")

        score_col = "Credit_Score" if "Credit_Score" in dataset.columns else None
        month_col = "Month" if "Month" in dataset.columns else None
        occupation_col = "Occupation" if "Occupation" in dataset.columns else None

        with st.container(border=True):
            st.markdown("#### Filter records")
            filter_col1, filter_col2, filter_col3 = st.columns(3)
            with filter_col1:
                score_options = sorted(dataset[score_col].dropna().astype(str).unique()) if score_col else []
                selected_scores = st.multiselect(
                    "Credit score category",
                    options=score_options,
                    default=score_options,
                    key="dashboard_score_filter",
                    placeholder="Choose categories",
                ) if score_col else []
            with filter_col2:
                month_options = sorted(dataset[month_col].dropna().astype(str).unique()) if month_col else []
                selected_months = st.multiselect(
                    "Month",
                    options=month_options,
                    default=month_options,
                    key="dashboard_month_filter",
                    placeholder="Choose months",
                ) if month_col else []
            with filter_col3:
                occupation_options = sorted(dataset[occupation_col].dropna().astype(str).unique()) if occupation_col else []
                selected_occupations = st.multiselect(
                    "Occupation",
                    options=occupation_options,
                    default=[],
                    help="Leave empty to include all occupations.",
                    key="dashboard_occupation_filter",
                    placeholder="All occupations",
                ) if occupation_col else []

        filtered = dataset.copy()
        if score_col:
            filtered = filtered[filtered[score_col].astype(str).isin(selected_scores)]
        if month_col:
            filtered = filtered[filtered[month_col].astype(str).isin(selected_months)]
        if occupation_col and selected_occupations:
            filtered = filtered[filtered[occupation_col].astype(str).isin(selected_occupations)]

        # KPI cards reflect the current filters. Dataset metrics are not model-accuracy metrics.
        missing_filtered = int(filtered.isna().sum().sum())
        missing_filtered_pct = missing_filtered / max(filtered.shape[0] * filtered.shape[1], 1) * 100
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Filtered Records", f"{len(filtered):,}", f"of {len(dataset):,} total")
        k2.metric("Dataset Features", f"{cols:,}")
        k3.metric("Missing Cells", f"{missing_filtered:,}", f"{missing_filtered_pct:.2f}% in filtered data")
        k4.metric("Duplicate Rows", f"{int(filtered.duplicated().sum()):,}")
        k5.metric("Saved Predictions", f"{history_count:,}", f"Latest: {latest_text}")

        st.divider()
        left, right = st.columns([1, 1])

        with left:
            st.subheader("Credit score distribution")
            if score_col and not filtered.empty:
                counts = filtered[score_col].fillna("Missing").astype(str).value_counts()
                dist = pd.DataFrame({
                    "Credit Score": counts.index,
                    "Records": counts.values,
                    "Share (%)": (counts.values / max(len(filtered), 1) * 100).round(2),
                })
                if px is not None:
                    fig = px.pie(
                        dist, names="Credit Score", values="Records", hole=0.58,
                        color="Credit Score",
                        color_discrete_map={
                            "Good": "#00E676", "Standard": "#FFC400",
                            "Poor": "#FF1744", "Bad": "#FF1744", "Missing": "#9E9E9E",
                        },
                    )
                    fig.update_layout(
                        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef",
                        margin=dict(l=10, r=10, t=18, b=10), legend_title_text="",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.bar_chart(dist.set_index("Credit Score")["Records"])
                st.dataframe(dist, use_container_width=True, hide_index=True)
            else:
                st.info("No rows match the selected filters, or Credit_Score is unavailable.")

        with right:
            st.subheader("Credit score by occupation")
            if score_col and occupation_col and not filtered.empty:
                occupation_counts = (
                    filtered.groupby([occupation_col, score_col], dropna=False)
                    .size().reset_index(name="Records")
                )
                # Limit the plot to the 15 occupations with the most filtered records.
                top_occupations = (
                    filtered[occupation_col].fillna("Missing").astype(str)
                    .value_counts().head(15).index.tolist()
                )
                plot_data = occupation_counts[
                    occupation_counts[occupation_col].fillna("Missing").astype(str).isin(top_occupations)
                ].copy()
                if px is not None:
                    fig = px.bar(
                        plot_data, x=occupation_col, y="Records", color=score_col,
                        barmode="stack",
                        color_discrete_map={
                            "Good": "#00E676", "Standard": "#FFC400",
                            "Poor": "#FF1744", "Bad": "#FF1744",
                        },
                    )
                    fig.update_layout(
                        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef",
                        margin=dict(l=10, r=10, t=18, b=70), xaxis_title="Occupation",
                        yaxis_title="Records", legend_title_text="Credit Score",
                    )
                    fig.update_xaxes(tickangle=-35)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.bar_chart(plot_data.pivot_table(
                        index=occupation_col, columns=score_col, values="Records",
                        aggfunc="sum", fill_value=0
                    ))
            else:
                st.info("Occupation and Credit_Score columns are needed for this chart.")

        st.divider()
        chart_left, chart_right = st.columns(2)

        numeric_candidates = [
            "Annual_Income", "Monthly_Inhand_Salary", "Outstanding_Debt",
            "Interest_Rate", "Credit_Utilization_Ratio", "Age",
        ]
        numeric_available = [c for c in numeric_candidates if c in filtered.columns]
        with chart_left:
            st.subheader("Financial metric distribution")
            if numeric_available and not filtered.empty:
                chosen_metric = st.selectbox(
                    "Choose a metric",
                    numeric_available,
                    key="dashboard_metric_select",
                )
                metric_values = safe_numeric(filtered[chosen_metric]).dropna()
                if not metric_values.empty:
                    q_low, q_high = metric_values.quantile([0.01, 0.99])
                    chart_values = metric_values[(metric_values >= q_low) & (metric_values <= q_high)]
                    st.caption("Chart excludes values outside the 1st–99th percentile range for readability; source data is unchanged.")
                    if px is not None:
                        fig = px.histogram(
                            pd.DataFrame({chosen_metric: chart_values}),
                            x=chosen_metric, nbins=35,
                            color_discrete_sequence=["#2dd4bf"],
                        )
                        fig.update_layout(
                            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef",
                            margin=dict(l=10, r=10, t=18, b=10), yaxis_title="Records",
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.bar_chart(chart_values.round(0).value_counts().sort_index().head(50))
                else:
                    st.info("No numeric values are available for this metric.")
            else:
                st.info("No supported financial metric is available for the selected rows.")

        with chart_right:
            st.subheader("Missing values by feature")
            if not filtered.empty:
                missing_by_col = filtered.isna().sum().sort_values(ascending=False)
                missing_by_col = missing_by_col[missing_by_col > 0].head(12)
                if not missing_by_col.empty:
                    missing_df = missing_by_col.rename_axis("Feature").reset_index(name="Missing Values")
                    if px is not None:
                        fig = px.bar(
                            missing_df, x="Missing Values", y="Feature",
                            orientation="h", color="Missing Values",
                            color_continuous_scale=["#0f766e", "#2dd4bf"],
                        )
                        fig.update_layout(
                            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef",
                            margin=dict(l=10, r=10, t=18, b=10),
                            coloraxis_showscale=False,
                        )
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.bar_chart(missing_by_col)
                else:
                    st.success("No missing values in the filtered records.")
            else:
                st.info("No rows match the selected filters.")

        st.divider()
        st.subheader("Dataset explorer")
        st.caption(f"{len(filtered):,} records match your filters. Preview is limited to 100 rows for easier browsing.")
        preview_tab, columns_tab = st.tabs(["📋 Records preview", "🧾 Column guide"])
        with preview_tab:
            if filtered.empty:
                st.info("No records match the current filters. Try clearing one or more filters.")
            else:
                st.dataframe(filtered.head(100), use_container_width=True, height=360, hide_index=True)
        with columns_tab:
            column_guide = pd.DataFrame({
                "Column": dataset.columns.astype(str),
                "Data type": [str(dataset[c].dtype) for c in dataset.columns],
                "Non-empty values": [int(dataset[c].notna().sum()) for c in dataset.columns],
                "Missing values": [int(dataset[c].isna().sum()) for c in dataset.columns],
            })
            st.dataframe(column_guide, use_container_width=True, hide_index=True, height=360)

        export_col1, export_col2 = st.columns([1, 3])
        with export_col1:
            st.download_button(
                "⬇ Download filtered CSV",
                data=filtered.to_csv(index=False).encode("utf-8-sig"),
                file_name="credit_score_filtered_analytics.csv",
                mime="text/csv",
                disabled=filtered.empty,
            )
        with export_col2:
            st.caption("Exports include only the filtered records. Your cleaned source CSV is never modified by dashboard filters.")

    # A separate panel for app-generated predictions, based on saved local history.
    st.divider()
    st.subheader("Prediction activity")
    if history.empty:
        st.info("No saved predictions yet. Generate predictions from the Predict Credit Score page to populate this panel.")
    else:
        history_copy = history.copy()
        if "Generated At" in history_copy.columns:
            # Parse timestamps once and display date/time in separate fields so
            # Streamlit's narrow metric cards cannot hide the time portion.
            history_copy["Generated At"] = pd.to_datetime(history_copy["Generated At"], errors="coerce")
            history_copy = history_copy.sort_values("Generated At", ascending=False, na_position="last")
        predicted_col = "Predicted Credit Score"
        if predicted_col in history_copy.columns:
            h1, h2, h3, h4 = st.columns([1.0, 1.15, 1.0, 1.0])
            h1.metric("Logged predictions", f"{len(history_copy):,}")
            h2.metric("Distinct predicted categories", f"{history_copy[predicted_col].nunique(dropna=True):,}")
            latest = history_copy["Generated At"].max() if "Generated At" in history_copy.columns else pd.NaT
            latest_date = latest.strftime("%d %b %Y") if pd.notna(latest) else "—"
            latest_time = latest.strftime("%I:%M:%S %p") if pd.notna(latest) else "—"
            # Compact custom cards keep date/time values from wrapping on narrower screens.
            with h3:
                st.markdown(
                    f"""<div style="border:1px solid rgba(128,128,128,.25);border-radius:8px;padding:10px 12px;min-height:86px;">
                    <div style="font-size:.78rem;line-height:1.2;color:var(--text-color);opacity:.75;margin-bottom:9px;">Latest prediction date</div>
                    <div style="font-size:1.12rem;font-weight:600;line-height:1.15;white-space:nowrap;letter-spacing:-.02em;">{latest_date}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with h4:
                st.markdown(
                    f"""<div style="border:1px solid rgba(128,128,128,.25);border-radius:8px;padding:10px 12px;min-height:86px;">
                    <div style="font-size:.78rem;line-height:1.2;color:var(--text-color);opacity:.75;margin-bottom:9px;">Latest prediction time</div>
                    <div style="font-size:1.02rem;font-weight:600;line-height:1.15;white-space:nowrap;letter-spacing:-.025em;">{latest_time}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            # Show timestamp components in separate columns for easy reading.
            if "Generated At" in history_copy.columns:
                activity_cols = [c for c in ["Generated At", predicted_col, "Top Probability"] if c in history_copy.columns]
                activity_table = history_copy[activity_cols].head(10).copy()
                activity_table["Date"] = activity_table["Generated At"].dt.strftime("%d %b %Y")
                activity_table["Time"] = activity_table["Generated At"].dt.strftime("%I:%M:%S %p")
                activity_table["Date"] = activity_table["Date"].fillna("Unavailable")
                activity_table["Time"] = activity_table["Time"].fillna("Unavailable")
                if "Top Probability" in activity_table.columns:
                    activity_table["Top Probability"] = pd.to_numeric(activity_table["Top Probability"], errors="coerce").map(lambda v: f"{v:.1%}" if pd.notna(v) else "Unavailable")
                activity_table = activity_table.drop(columns=["Generated At"])
                activity_table = activity_table[[c for c in ["Date", "Time", predicted_col, "Top Probability"] if c in activity_table.columns]]
                st.markdown("**Recent prediction records**")
                st.dataframe(activity_table, use_container_width=True, hide_index=True)

            prediction_counts = (
                history_copy[predicted_col].fillna("Unknown").astype(str)
                .value_counts().rename_axis("Predicted Category").reset_index(name="Predictions")
            )
            if px is not None:
                fig = px.bar(
                    prediction_counts, x="Predicted Category", y="Predictions",
                    color="Predicted Category",
                    color_discrete_map={
                        "Good": "#00E676", "Standard": "#FFC400",
                        "Poor": "#FF1744", "Bad": "#FF1744",
                    },
                )
                fig.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef",
                    margin=dict(l=10, r=10, t=18, b=10), showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.bar_chart(prediction_counts.set_index("Predicted Category"))
            st.caption("These are model-generated predictions saved by this app, not verified actual credit scores or model accuracy.")
        else:
            st.warning("Prediction history exists, but its expected prediction-category column is missing.")

    st.caption("Dataset charts describe the cleaned CSV. Prediction activity describes the app's local history. Neither is a substitute for a proper held-out model evaluation.")

# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------
elif page == "Predict Credit Score":
    st.markdown("<div class='section-kicker'>Prediction workspace</div><h1>Credit Profile Assessment</h1><p class='small-note'>Complete the profile below to generate a model-based credit category estimate.</p>", unsafe_allow_html=True)
    st.info("Use realistic values and the available categories. The saved model and preprocessing pipeline are used as-is.")

    occupation_options = get_category_options("Occupation", [
        "Accountant", "Architect", "Developer", "Doctor", "Engineer",
        "Entrepreneur", "Journalist", "Lawyer", "Manager", "Mechanic",
        "Media_Manager", "Musician", "Scientist", "Teacher", "Writer", "_______",
    ])
    month_options = get_category_options("Month", [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ])
    credit_mix_options = get_category_options("Credit_Mix", ["Good", "Standard", "Bad"])
    minimum_options = get_category_options("Payment_of_Min_Amount", ["Yes", "No", "NM"])
    behaviour_options = get_category_options("Payment_Behaviour", [
        "Low_spent_Small_value_payments", "Low_spent_Medium_value_payments",
        "Low_spent_Large_value_payments", "High_spent_Small_value_payments",
        "High_spent_Medium_value_payments", "High_spent_Large_value_payments", "!@9#%8",
    ])

    loan_type_options = [
        "Auto Loan", "Credit-Builder Loan", "Personal Loan", "Home Equity Loan",
        "Mortgage Loan", "Student Loan", "Payday Loan", "Debt Consolidation Loan",
    ]

    with st.form("credit_score_form"):
        st.subheader("Customer Reference (optional)")
        customer_reference_id = st.text_input(
            "Customer ID / Reference ID",
            placeholder="e.g., CUST-1001",
            help="Optional label used only to group this prediction in Customer Credit Profile. It is not sent to the ML model. Use the same reference ID for the same customer each time.",
        )
        st.subheader("Personal & Financial Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            month = st.selectbox("Month", month_options)
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            occupation = st.selectbox("Occupation", occupation_options)
            annual_income = st.number_input("Annual Income", min_value=0.0, value=50000.0, step=1000.0)
        with c2:
            monthly_salary = st.number_input("Monthly In-hand Salary", min_value=0.0, value=3500.0, step=100.0)
            bank_accounts = st.number_input("Number of Bank Accounts", min_value=0, max_value=20, value=3)
            credit_cards = st.number_input("Number of Credit Cards", min_value=0, max_value=20, value=3)
            interest_rate = st.number_input("Interest Rate", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
        with c3:
            number_of_loans = st.number_input("Number of Loans", min_value=0, max_value=20, value=2)
            delayed_due_date = st.number_input("Delay from Due Date (days)", min_value=0, max_value=365, value=5)
            delayed_payments = st.number_input("Number of Delayed Payments", min_value=0, max_value=100, value=5)
            changed_credit_limit = st.number_input("Changed Credit Limit", min_value=0.0, value=10.0, step=1.0)

        st.divider()
        st.subheader("Credit Profile")
        c4, c5, c6 = st.columns(3)
        with c4:
            credit_inquiries = st.number_input("Credit Inquiries", min_value=0, max_value=100, value=4)
            credit_mix = st.selectbox("Credit Mix", credit_mix_options)
            outstanding_debt = st.number_input("Outstanding Debt", min_value=0.0, value=1000.0, step=100.0)
        with c5:
            utilization = st.number_input("Credit Utilization Ratio (%)", min_value=0.0, max_value=100.0, value=30.0)
            payment_minimum = st.selectbox("Payment of Minimum Amount", minimum_options)
            total_emi = st.number_input("Total Monthly EMI", min_value=0.0, value=100.0, step=10.0)
        with c6:
            amount_invested = st.number_input("Amount Invested Monthly", min_value=0.0, value=100.0, step=10.0)
            payment_behaviour = st.selectbox("Payment Behaviour", behaviour_options)
            monthly_balance = st.number_input("Monthly Balance", min_value=0.0, value=500.0, step=50.0)

        st.divider()
        st.subheader("Credit History & Loans")
        c7, c8 = st.columns(2)
        with c7:
            history_years = st.number_input("Credit History (Years)", min_value=0, max_value=50, value=10)
            history_months = st.number_input("Additional Months", min_value=0, max_value=11, value=0)
        with c8:
            loan_types = st.multiselect("Loan Types", loan_type_options, default=["Auto Loan", "Personal Loan"])

        submitted = st.form_submit_button("Generate Prediction", type="primary", use_container_width=True)

    if submitted:
        input_values = {
            "Month": month,
            "Age": age,
            "Occupation": occupation,
            "Annual_Income": annual_income,
            "Monthly_Inhand_Salary": monthly_salary,
            "Num_Bank_Accounts": bank_accounts,
            "Num_Credit_Card": credit_cards,
            "Interest_Rate": interest_rate,
            "Num_of_Loan": number_of_loans,
            "Delay_from_due_date": delayed_due_date,
            "Num_of_Delayed_Payment": delayed_payments,
            "Changed_Credit_Limit": changed_credit_limit,
            "Num_Credit_Inquiries": credit_inquiries,
            "Credit_Mix": credit_mix,
            "Outstanding_Debt": outstanding_debt,
            "Credit_Utilization_Ratio": utilization,
            "Payment_of_Min_Amount": payment_minimum,
            "Total_EMI_per_month": total_emi,
            "Amount_invested_monthly": amount_invested,
            "Payment_Behaviour": payment_behaviour,
            "Monthly_Balance": monthly_balance,
            "Credit_History_Months": history_years * 12 + history_months,
            "Number_of_Loan_Types": len(loan_types),
        }

        try:
            expected_features = list(preprocessor.feature_names_in_)
            missing_features = [name for name in expected_features if name not in input_values]
            if missing_features:
                raise ValueError(f"Required model features are missing: {missing_features}")

            input_df = pd.DataFrame([[input_values[name] for name in expected_features]], columns=expected_features)
            transformed = preprocessor.transform(input_df)
            encoded_prediction = model.predict(transformed)
            prediction = str(label_encoder.inverse_transform(encoded_prediction)[0])
            prediction_generated_at = datetime.now().isoformat(timespec="seconds")

            st.divider()
            st.subheader("Prediction Result")
            result_col, probability_col = st.columns([1, 2])
            with result_col:
                st.markdown(
                    f"""<div style="border:1px solid {score_color(prediction)}; border-radius:16px; padding:22px; background:rgba(30,41,59,.7)">
                    <div style="color:#94a3b8; font-size:.85rem">PREDICTED CATEGORY</div>
                    <div style="font-size:2rem; font-weight:800; color:{score_color(prediction)}">{prediction}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            probability_df = None
            with probability_col:
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(transformed)[0]
                    encoded_classes = getattr(model, "classes_", range(len(probabilities)))
                    class_names = label_encoder.inverse_transform(pd.Series(encoded_classes).astype(int).to_numpy())
                    probability_df = pd.DataFrame({
                        "Credit Score": class_names,
                        "Probability": probabilities,
                    }).sort_values("Probability", ascending=False)
                    st.write("**Model-estimated class probabilities**")
                    if px is not None:
                        fig = px.bar(probability_df.sort_values("Probability"), x="Probability", y="Credit Score", orientation="h",
                                     text=probability_df.sort_values("Probability")["Probability"].map(lambda value: f"{value:.1%}"),
                                     color="Credit Score", color_discrete_map={"Good":"#00E676", "Standard":"#FFC400", "Poor":"#FF1744", "Bad":"#FF1744"})
                        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef", margin=dict(l=10,r=10,t=15,b=10), xaxis_tickformat=".0%", xaxis_title="Estimated probability", yaxis_title="", showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        for _, row in probability_df.iterrows():
                            st.write(f"{row['Credit Score']} — {row['Probability']:.2%}")
                            st.progress(float(row["Probability"]))
                else:
                    st.info("This model does not provide class probabilities.")

            # Explain practical next steps for the predicted category.
            plan_heading, plan_intro, plan_tips = build_credit_improvement_plan(prediction, input_values)
            st.divider()
            st.subheader("Your Personal Credit Improvement Plan")
            st.markdown(f"### {plan_heading}")
            st.write(plan_intro)
            for tip_title, tip_text in plan_tips:
                st.markdown(f"**{tip_title}**")
                st.write(tip_text)
            st.caption(
                "These are general educational suggestions based on the submitted profile, not a guarantee that the model will predict a different category. "
                "Actual credit-reporting rules vary by lender and country; check your official credit report and contact your lender for account-specific advice."
            )

            # Persist every successful submission so history survives app reruns/restarts.
            save_prediction_history(
                prediction=prediction,
                input_df=input_df,
                probability_df=probability_df,
                generated_at=prediction_generated_at,
                customer_id=customer_reference_id,
            )
            storage_target = st.session_state.get("last_history_storage", "PostgreSQL")
            st.success(f"Prediction saved to: {storage_target}.")

            st.warning(
                "This is an educational estimate, not a credit bureau score or lending decision. "
                "Probabilities may not be calibrated. Feature engineering must match the original training pipeline."
            )
            st.subheader("Download your prediction report")
            report_col1, report_col2 = st.columns(2)
            report_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_summary = pd.DataFrame([{"Predicted Credit Score": prediction, "Generated At": datetime.now().isoformat(timespec="seconds")}])
            report_inputs = input_df.copy()
            report_inputs.insert(0, "Section", "Submitted Input")
            report_summary.insert(0, "Section", "Prediction Summary")
            report_parts = [report_summary, report_inputs]
            if probability_df is not None:
                probability_export = probability_df.copy()
                probability_export["Probability"] = (probability_export["Probability"] * 100).round(3)
                probability_export.insert(0, "Section", "Class Probability (%)")
                report_parts.append(probability_export)
            csv_report = pd.concat(report_parts, ignore_index=True, sort=False).to_csv(index=False).encode("utf-8-sig")
            html_report = build_html_report(prediction, input_df, probability_df).encode("utf-8")
            with report_col1:
                st.download_button("Download HTML report", data=html_report,
                                   file_name=f"credit_prediction_report_{report_timestamp}.html",
                                   mime="text/html", use_container_width=True)
            with report_col2:
                st.download_button("Download CSV report", data=csv_report,
                                   file_name=f"credit_prediction_report_{report_timestamp}.csv",
                                   mime="text/csv", use_container_width=True)

            with st.expander("Review submitted model inputs"):
                st.dataframe(input_df, use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Check the saved artifacts, expected input categories, and the original feature-engineering logic.")

# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------
elif page == "Prediction History":
    st.markdown(
        f"<div class='section-kicker'>{'PostgreSQL database' if POSTGRES_CONNECTED else 'PostgreSQL unavailable'}</div><h1>Prediction History</h1>"
        "<p class='small-note'>Review past predictions saved in PostgreSQL.</p>",
        unsafe_allow_html=True,
    )
    history = load_prediction_history()
    if history.empty:
        st.info("No predictions have been saved yet. Go to **Predict Credit Score**, submit a profile, and the result will appear here.")
    else:
        history_display = history.copy()
        if "Top Probability" in history_display.columns:
            history_display["Top Probability"] = pd.to_numeric(history_display["Top Probability"], errors="coerce")
            history_display["Top Probability"] = history_display["Top Probability"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "Unavailable")
        total_predictions = len(history)
        latest_prediction = str(history.iloc[-1].get("Predicted Credit Score", "Unknown"))
        unique_categories = int(history["Predicted Credit Score"].nunique()) if "Predicted Credit Score" in history else 0
        k1, k2, k3 = st.columns(3)
        k1.metric("Saved Predictions", f"{total_predictions:,}")
        k2.metric("Latest Prediction", latest_prediction)
        k3.metric("Categories Seen", f"{unique_categories}")

        st.divider()
        if "Predicted Credit Score" in history.columns:
            count_df = history["Predicted Credit Score"].value_counts().rename_axis("Credit Score").reset_index(name="Predictions")
            chart_col, info_col = st.columns([1, 1.2])
            with chart_col:
                st.subheader("Prediction Category Breakdown")
                if px is not None:
                    fig = px.pie(count_df, names="Credit Score", values="Predictions", hole=0.58,
                                 color="Credit Score", color_discrete_map={"Good":"#00E676", "Standard":"#FFC400", "Poor":"#FF1744", "Bad":"#FF1744"})
                    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef", margin=dict(l=8,r=8,t=15,b=8), legend_title_text="")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.bar_chart(count_df.set_index("Credit Score"), color="#2dd4bf")
            with info_col:
                st.subheader("Saved Prediction Records")
                visible_columns = [c for c in ["Generated At", "Predicted Credit Score", "Top Probability"] if c in history_display.columns]
                st.dataframe(history_display[visible_columns].iloc[::-1], use_container_width=True, hide_index=True)

        st.subheader("Inspect a saved prediction")
        row_labels = []
        for idx, row in history.iterrows():
            row_labels.append(f"{row.get('Generated At', 'Unknown time')} — {row.get('Predicted Credit Score', 'Unknown category')} (record {idx + 1})")
        selected_label = st.selectbox("Choose a prediction", row_labels, index=len(row_labels) - 1)
        selected_position = row_labels.index(selected_label)
        selected_row = history.iloc[selected_position]
        with st.expander("Submitted profile and class probabilities", expanded=True):
            try:
                profile_data = json.loads(selected_row.get("Input Profile JSON", "{}"))
                st.dataframe(pd.DataFrame([profile_data]), use_container_width=True, hide_index=True)
            except (TypeError, ValueError, json.JSONDecodeError):
                st.caption("The stored profile details are not available for this record.")
            try:
                probs_data = json.loads(selected_row.get("Class Probabilities JSON", "{}"))
                if probs_data:
                    probs_df = pd.DataFrame({"Credit Score": list(probs_data.keys()), "Probability": list(probs_data.values())})
                    probs_df["Probability"] = pd.to_numeric(probs_df["Probability"], errors="coerce")
                    if px is not None:
                        fig = px.bar(probs_df.sort_values("Probability"), x="Probability", y="Credit Score", orientation="h", color="Credit Score", color_discrete_map={"Good":"#00E676", "Standard":"#FFC400", "Poor":"#FF1744", "Bad":"#FF1744"})
                        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef", margin=dict(l=8,r=8,t=15,b=8), xaxis_tickformat=".0%", xaxis_title="Estimated probability", yaxis_title="", showlegend=False)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.dataframe(probs_df, use_container_width=True, hide_index=True)
            except (TypeError, ValueError, json.JSONDecodeError):
                st.caption("Stored class probabilities are not available for this record.")

        st.download_button(
            "Download full prediction history (CSV)",
            data=history.to_csv(index=False).encode("utf-8-sig"),
            file_name="credit_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(f"Database table: {POSTGRES_CONFIG['dbname']}.public.prediction_history")
        st.warning("Prediction history contains submitted financial profile values. Keep database access restricted.")
        confirm_clear = st.checkbox(
            "I understand this permanently deletes all prediction history from PostgreSQL."
        )
        if st.button("Clear prediction history", disabled=not confirm_clear, type="secondary"):
            try:
                with get_db_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM prediction_history")
                    conn.commit()
                st.success("Prediction history deleted from PostgreSQL.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not clear prediction history: {exc}")

# --------------------------------------------------
# CUSTOMER CREDIT PROFILE
# --------------------------------------------------
elif page == "Customer Credit Profile":
    st.markdown("## Customer Credit Profile")
    st.write(
        "Review a customer's saved prediction history and, when the loaded dataset contains "
        "Customer_ID, inspect matching monthly dataset records."
    )
    st.info(
        "Use the same Customer ID / Reference ID when generating predictions for the same person. "
        "This reference is stored with history only; it is not a model feature and does not change predictions."
    )

    history = load_prediction_history()
    if history.empty:
        history = pd.DataFrame(columns=["Generated At", "Customer ID", "Predicted Credit Score", "Top Probability", "Input Profile JSON", "Class Probabilities JSON"])
    elif "Customer ID" not in history.columns:
        # Backward compatibility for prediction-history records saved before customer linking.
        history["Customer ID"] = ""

    history["Customer ID"] = history["Customer ID"].fillna("").astype(str).str.strip()
    linked_history = history[history["Customer ID"] != ""].copy()
    dataset_has_customer_id = dataset is not None and "Customer_ID" in dataset.columns

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Linked customer references", f"{linked_history['Customer ID'].nunique():,}")
    metric2.metric("Linked predictions", f"{len(linked_history):,}")
    metric3.metric("Dataset customer ID", "Available" if dataset_has_customer_id else "Not available")

    if not dataset_has_customer_id:
        st.caption(
            "The currently loaded cleaned dataset does not expose a Customer_ID column, so dataset-level monthly records cannot be joined to a customer. "
            "This page will use prediction records explicitly saved with a reference ID."
        )

    if linked_history.empty:
        st.warning("No predictions are linked to a customer reference yet.")
        st.markdown(
            "**How to use this feature**\n"
            "1. Open **Predict Credit Score**.\n"
            "2. Enter a consistent value in **Customer ID / Reference ID**.\n"
            "3. Generate a prediction.\n"
            "4. Return here to review that customer's prediction history."
        )
        if not history.empty:
            st.caption(f"There are {len(history):,} older or unlinked prediction records. They remain in Prediction History and are not automatically assigned to a customer.")
    else:
        customer_ids = sorted(linked_history["Customer ID"].unique().tolist())
        selected_customer_id = st.selectbox("Select a customer reference", customer_ids)
        profile_history = linked_history[linked_history["Customer ID"] == selected_customer_id].copy()
        if "Generated At" in profile_history.columns:
            profile_history["Generated At"] = pd.to_datetime(profile_history["Generated At"], errors="coerce")
            profile_history = profile_history.sort_values("Generated At", ascending=False)

        latest = profile_history.iloc[0]
        latest_score = str(latest.get("Predicted Credit Score", "—"))
        latest_probability = pd.to_numeric(pd.Series([latest.get("Top Probability")]), errors="coerce").iloc[0]
        first_col, second_col, third_col = st.columns(3)
        first_col.metric("Latest predicted category", latest_score)
        second_col.metric("Predictions on record", f"{len(profile_history):,}")
        third_col.metric("Latest estimated probability", f"{latest_probability:.1%}" if pd.notna(latest_probability) else "Not available")

        st.subheader("Prediction timeline")
        timeline_columns = [c for c in ["Generated At", "Predicted Credit Score", "Top Probability"] if c in profile_history.columns]
        timeline = profile_history[timeline_columns].copy()
        if "Top Probability" in timeline.columns:
            timeline["Top Probability"] = pd.to_numeric(timeline["Top Probability"], errors="coerce")
        st.dataframe(timeline, use_container_width=True, hide_index=True)
        if px is not None and "Generated At" in profile_history.columns and "Top Probability" in profile_history.columns:
            chart_data = profile_history.dropna(subset=["Generated At"]).sort_values("Generated At")
            chart_data["Top Probability"] = pd.to_numeric(chart_data["Top Probability"], errors="coerce")
            chart_data = chart_data.dropna(subset=["Top Probability"])
            if not chart_data.empty:
                fig = px.line(chart_data, x="Generated At", y="Top Probability", markers=True, title="Model-estimated top probability over time")
                fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef", yaxis_tickformat=".0%", yaxis_title="Estimated probability", xaxis_title="Prediction date")
                st.plotly_chart(fig, use_container_width=True)

        st.subheader("Latest submitted financial profile")
        try:
            profile_data = json.loads(str(latest.get("Input Profile JSON", "{}")))
            if profile_data:
                st.dataframe(pd.DataFrame([profile_data]), use_container_width=True, hide_index=True)
            else:
                st.caption("No saved input profile is available for the latest prediction.")
        except (TypeError, ValueError, json.JSONDecodeError):
            st.caption("The saved input profile could not be read for this record.")

        st.download_button(
            "Download this customer's prediction history (CSV)",
            data=profile_history.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"customer_credit_profile_{re.sub(r'[^A-Za-z0-9_-]+', '_', selected_customer_id)}.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if dataset_has_customer_id:
            dataset_matches = dataset[dataset["Customer_ID"].astype(str).str.strip() == selected_customer_id]
            if not dataset_matches.empty:
                st.subheader("Matching monthly dataset records")
                st.dataframe(dataset_matches, use_container_width=True, hide_index=True)
            else:
                st.caption("No dataset rows match this reference ID. The prediction reference may be an app-only ID rather than a source-dataset Customer_ID.")

    st.caption("Privacy note: customer references and submitted financial profiles can be sensitive. Use non-identifying reference IDs where possible and restrict access to saved history.")

# --------------------------------------------------
# MODEL INSIGHTS
# --------------------------------------------------
elif page == "Model Insights":
    st.markdown("## Model Insights")
    st.write(
        "Evaluate the saved Random Forest without retraining it, inspect its "
        "class-level errors, and compare the previously recorded candidate-model results."
    )

    # Evaluate the existing saved model on a deterministic subset of the cleaned dataset.
    # This does not fit or overwrite any model artifacts. It is a diagnostic evaluation;
    # it is only a true held-out score if these rows were not used during model training.
    st.subheader("Saved Random Forest: Evaluation Metrics")
    evaluation_ready = (
        dataset is not None
        and "Credit_Score" in dataset.columns
        and hasattr(preprocessor, "feature_names_in_")
        and train_test_split is not None
    )

    if not evaluation_ready:
        st.warning(
            "Live evaluation is unavailable. Confirm the cleaned dataset includes "
            "Credit_Score, the saved preprocessor exposes feature_names_in_, and scikit-learn is installed."
        )
    else:
        try:
            expected_features = list(preprocessor.feature_names_in_)
            evaluation_source = dataset.copy()

            # Derive engineered model inputs from the original cleaned-data fields when
            # those engineered columns were not saved into the CSV. This is evaluation-
            # only feature preparation; it does not retrain or modify saved artifacts.
            if "Credit_History_Months" in expected_features and "Credit_History_Months" not in evaluation_source.columns:
                if "Credit_History_Age" in evaluation_source.columns:
                    def _history_age_to_months(value):
                        if pd.isna(value):
                            return float("nan")
                        text_value = str(value).strip().lower()
                        years_match = re.search(r"(-?\d+)\s*years?", text_value)
                        months_match = re.search(r"(-?\d+)\s*months?", text_value)
                        if years_match or months_match:
                            years = int(years_match.group(1)) if years_match else 0
                            months = int(months_match.group(1)) if months_match else 0
                            return years * 12 + months
                        # Support datasets where history age is already numeric.
                        numeric_value = pd.to_numeric(text_value, errors="coerce")
                        return float(numeric_value) if pd.notna(numeric_value) else float("nan")
                    evaluation_source["Credit_History_Months"] = evaluation_source["Credit_History_Age"].map(_history_age_to_months)

            if "Number_of_Loan_Types" in expected_features and "Number_of_Loan_Types" not in evaluation_source.columns:
                if "Type_of_Loan" in evaluation_source.columns:
                    def _count_loan_types(value):
                        if pd.isna(value):
                            return 0
                        text_value = str(value).strip()
                        if not text_value or text_value.lower() in {"nan", "none", "not specified", "no data", "_"}:
                            return 0
                        loan_types = [part.strip() for part in text_value.split(",")]
                        ignored = {"", "nan", "none", "not specified", "no data", "_"}
                        return len({loan_type.lower() for loan_type in loan_types if loan_type and loan_type.lower() not in ignored})
                    evaluation_source["Number_of_Loan_Types"] = evaluation_source["Type_of_Loan"].map(_count_loan_types)
                elif "Num_of_Loan" in evaluation_source.columns:
                    evaluation_source["Number_of_Loan_Types"] = pd.to_numeric(evaluation_source["Num_of_Loan"], errors="coerce")

            missing_columns = [col for col in expected_features if col not in evaluation_source.columns]
            if missing_columns:
                raise ValueError(
                    f"Dataset is missing model input columns: {missing_columns}. "
                    "The app could not derive them from the available source columns."
                )

            evaluation_data = evaluation_source[expected_features + ["Credit_Score"]].copy()
            evaluation_data = evaluation_data.dropna(subset=["Credit_Score"])
            evaluation_data["Credit_Score"] = evaluation_data["Credit_Score"].astype(str).str.strip()
            valid_labels = set(map(str, label_encoder.classes_))
            evaluation_data = evaluation_data[evaluation_data["Credit_Score"].isin(valid_labels)]
            if len(evaluation_data) < 10:
                raise ValueError("There are too few valid labeled rows for an evaluation split.")

            X_all = evaluation_data[expected_features]
            y_all = label_encoder.transform(evaluation_data["Credit_Score"])
            class_ids = list(range(len(label_encoder.classes_)))
            class_counts = pd.Series(y_all).value_counts()
            stratify_labels = y_all if (len(class_counts) > 1 and class_counts.min() >= 2) else None
            _, X_test, _, y_test = train_test_split(
                X_all, y_all, test_size=0.20, random_state=42, stratify=stratify_labels
            )
            X_test_transformed = preprocessor.transform(X_test)
            y_pred = model.predict(X_test_transformed)
            y_test_labels = label_encoder.inverse_transform(pd.Series(y_test).astype(int).to_numpy())
            y_pred_labels = label_encoder.inverse_transform(pd.Series(y_pred).astype(int).to_numpy())

            eval_accuracy = accuracy_score(y_test_labels, y_pred_labels)
            eval_precision = precision_score(y_test_labels, y_pred_labels, average="macro", zero_division=0)
            eval_recall = recall_score(y_test_labels, y_pred_labels, average="macro", zero_division=0)
            eval_f1 = f1_score(y_test_labels, y_pred_labels, average="macro", zero_division=0)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{eval_accuracy:.2%}")
            m2.metric("Macro Precision", f"{eval_precision:.2%}")
            m3.metric("Macro Recall", f"{eval_recall:.2%}")
            m4.metric("Macro F1-score", f"{eval_f1:.2%}")
            st.caption(
                f"Evaluated {len(y_test):,} rows (20% deterministic split; random_state=42). "
                "The model was not retrained. Treat these metrics as a valid test score only if "
                "the evaluation rows were excluded from the model's original training data."
            )

            eval_tab1, eval_tab2 = st.tabs(["Confusion Matrix", "Per-class Report"])
            class_names = [str(name) for name in label_encoder.classes_]
            with eval_tab1:
                cm = confusion_matrix(y_test_labels, y_pred_labels, labels=class_names)
                cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
                cm_df.index.name = "Actual ↓ / Predicted →"
                if px is not None:
                    fig = px.imshow(
                        cm_df, text_auto=True, aspect="auto", color_continuous_scale="Teal",
                        labels=dict(x="Predicted category", y="Actual category", color="Rows"),
                    )
                    fig.update_layout(
                        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef",
                        margin=dict(l=10, r=10, t=20, b=10),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.dataframe(cm_df, use_container_width=True)
                st.caption("Diagonal cells are correct predictions; off-diagonal cells show category mix-ups.")
                st.download_button(
                    "Download confusion matrix CSV",
                    data=cm_df.to_csv().encode("utf-8-sig"),
                    file_name="credit_score_confusion_matrix.csv",
                    mime="text/csv",
                )

            with eval_tab2:
                report_dict = classification_report(
                    y_test_labels, y_pred_labels, labels=class_names,
                    target_names=class_names, output_dict=True, zero_division=0,
                )
                report_df = pd.DataFrame(report_dict).transpose()
                report_df.index.name = "Credit Score Category"
                st.dataframe(report_df.style.format({
                    "precision": "{:.2%}", "recall": "{:.2%}",
                    "f1-score": "{:.2%}", "support": "{:.0f}",
                }), use_container_width=True)
                st.download_button(
                    "Download per-class report CSV",
                    data=report_df.to_csv().encode("utf-8-sig"),
                    file_name="credit_score_classification_report.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.warning(f"Could not calculate live evaluation metrics: {exc}")
            st.caption("The saved model files were not modified. Check that the dataset schema matches the model's training features.")

    st.divider()
    st.subheader("Previously Recorded Model Comparison")
    st.caption("These values are historical results recorded in the training notebook, not metrics recalculated for the other models here.")
    model_results = pd.DataFrame({
        "Model": ["Decision Tree", "Random Forest", "XGBoost", "KNN"],
        "Accuracy": [65.80, 67.55, 68.90, 57.70],
        "Macro F1": [63.79, 66.54, 66.41, 57.23],
    })

    best_accuracy_row = model_results.loc[model_results["Accuracy"].idxmax()]
    best_f1_row = model_results.loc[model_results["Macro F1"].idxmax()]
    metric_col1, metric_col2 = st.columns(2)
    with metric_col1:
        st.metric("Highest Recorded Accuracy", f"{best_accuracy_row['Accuracy']:.2f}%", str(best_accuracy_row["Model"]))
    with metric_col2:
        st.metric("Highest Recorded Macro F1", f"{best_f1_row['Macro F1']:.2f}%", str(best_f1_row["Model"]))

    st.dataframe(model_results.style.format({"Accuracy": "{:.2f}%", "Macro F1": "{:.2f}%"}), use_container_width=True, hide_index=True)
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Accuracy Comparison")
        if px is not None:
            fig = px.bar(model_results, x="Model", y="Accuracy", color="Model", text="Accuracy", color_discrete_sequence=["#00E676", "#60a5fa", "#FFC400", "#FF1744"])
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef", margin=dict(l=10,r=10,t=15,b=10), showlegend=False, yaxis_title="Accuracy (%)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(model_results.set_index("Model")[["Accuracy"]])
    with chart_col2:
        st.subheader("Macro F1 Comparison")
        if px is not None:
            fig = px.bar(model_results, x="Model", y="Macro F1", color="Model", text="Macro F1", color_discrete_sequence=["#00E676", "#60a5fa", "#FFC400", "#FF1744"])
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef", margin=dict(l=10,r=10,t=15,b=10), showlegend=False, yaxis_title="Macro F1 (%)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(model_results.set_index("Model")[["Macro F1"]])

    st.info(
        "Macro precision, recall, and F1 give each credit-score category equal weight. "
        "Feature importance below describes global model behavior, not causality or an individual explanation."
    )
    st.divider()
    st.subheader("Random Forest Feature Importance")
    importance_df = make_feature_importance()
    if importance_df is None:
        st.info("This model does not expose feature_importances_.")
    elif importance_df.empty:
        st.info("No feature-importance values are available.")
    else:
        st.metric("Transformed Features", len(importance_df))
        max_top_n = min(30, len(importance_df))
        top_n = st.slider("Number of features to display", min_value=min(5, max_top_n), max_value=max_top_n, value=min(15, max_top_n))
        top_features = importance_df.head(top_n).copy()
        top_features["Feature"] = top_features["Feature"].astype(str).str.replace("numeric__", "", regex=False).str.replace("categorical__", "", regex=False)
        if px is not None:
            importance_plot = top_features.sort_values("Importance", ascending=True)
            fig = px.bar(importance_plot, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale=["#0f766e", "#00E676"])
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#d9e9ef", margin=dict(l=10,r=10,t=15,b=10), coloraxis_showscale=False, xaxis_title="Feature importance", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(top_features.set_index("Feature")["Importance"])
        display_features = top_features.copy()
        display_features["Importance (%)"] = (display_features["Importance"] * 100).round(3)
        st.dataframe(display_features, use_container_width=True)
        st.download_button("Download feature importance CSV", data=importance_df.to_csv(index=False).encode("utf-8"), file_name="model_feature_importance.csv", mime="text/csv")

elif page == "About":
    st.markdown("## About This Project")
    st.markdown(
        """
        **Credit Score Prediction and Analytics System**

        This is an educational Streamlit application that uses an already-trained **Random Forest classifier** to predict a credit-score category from a submitted profile. It loads the existing model, preprocessor and label encoder from the `artifacts` folder; the app does not retrain or overwrite them.
        """
    )

    st.subheader("What the application currently does")
    feature_col1, feature_col2 = st.columns(2)
    with feature_col1:
        st.markdown("**Prediction and analytics**")
        st.markdown(
            "- Predict a credit-score category from the input form.\n"
            "- Generate downloadable prediction reports.\n"
            "- Explore the cleaned dataset with filters, summary metrics, charts, missing-value checks and a column guide.\n"
            "- Review saved-model feature importance and evaluation results when the dataset schema supports them."
        )
    with feature_col2:
        st.markdown("**Data storage**")
        st.markdown(
            "- Save prediction history and submitted profile details in PostgreSQL.\\n"
            "- Read prediction history from the PostgreSQL prediction_history table.\\n"

            "- Group saved predictions by an optional Customer ID / Reference ID and review a customer-level prediction timeline."
        )

    st.subheader("Technology stack")
    st.markdown("Python · Pandas · Streamlit · scikit-learn · Joblib · PostgreSQL · psycopg · Plotly (optional charts)")

    st.subheader("Important notes")
    st.markdown(
        "- The cleaned CSV is used for dashboard analytics and, where compatible, saved-model evaluation. Dashboard filters do not modify the source file.\n"
        "- Customer Credit Profile groups prediction history only when the same optional reference ID is entered; older records remain unlinked.\n"
        "- Evaluation metrics depend on compatible input features and a suitable labelled dataset. They should not be interpreted as proof of real-world lending performance."
    )
    st.warning(
        "This tool is for educational and exploratory use. It is not a credit bureau, does not provide an official credit score, and should not be used as the sole basis for lending, employment, housing or other consequential decisions."
    )
    st.caption("Project files and saved model artifacts remain local to the configured project directory; PostgreSQL stores prediction history.")
