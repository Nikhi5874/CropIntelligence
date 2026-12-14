
from pathlib import Path
import json

import pandas as pd
import streamlit as st
import plotly.express as px

# ============================================================
# CROPINTELLIGENCE
# Agricultural AI Research & Analytics Platform
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_DIR / "reports"
RF06_DIR = REPORT_DIR / "rf06"
TEST_DIR = REPORT_DIR / "rf06_test_evaluation"
RF07_DIR = REPORT_DIR / "rf07_error_analysis"
RF08_DIR = REPORT_DIR / "batch_predictions"
RF10_DIR = REPORT_DIR / "rf10"
RF11B_DIR = REPORT_DIR / "rf11b"
RF12_DIR = REPORT_DIR / "rf12"
RF13_DIR = REPORT_DIR / "rf13"

CROPS = [
    "barley",
    "wheat",
    "rapeseed",
    "corn",
    "permanent meadows",
    "temporary meadows",
]

CROP_ICONS = ["🌾", "🌿", "🌼", "🌽", "🌱", "🍀"]

# ---------------- PAGE CONFIGURATION -----------------------

st.set_page_config(
    page_title="CropIntelligence | Agricultural AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------- THEME STATE -----------------------------

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

DARK = st.session_state.dark_mode

if DARK:
    THEME = {
        "bg": "#0D1726",
        "surface": "#162438",
        "surface2": "#1C2D43",
        "text": "#E8F0FA",
        "muted": "#A7B6C9",
        "border": "#30435B",
        "teal": "#35C7B2",
        "teal_hover": "#249F91",
        "sidebar": "#101B2D",
        "chart_bg": "#162438",
        "grid": "#30435B",
        "hero1": "#101B2D",
        "hero2": "#087F73",
    }
else:
    THEME = {
        "bg": "#F3F6FA",
        "surface": "#FFFFFF",
        "surface2": "#F8FAFC",
        "text": "#192B40",
        "muted": "#718096",
        "border": "#E2E8F0",
        "teal": "#087F73",
        "teal_hover": "#075F58",
        "sidebar": "#101B2D",
        "chart_bg": "#FFFFFF",
        "grid": "#E2E8F0",
        "hero1": "#101B2D",
        "hero2": "#087F73",
    }


# ---------------- DESIGN SYSTEM ----------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: __BG__;
    --surface: __SURFACE__;
    --surface2: __SURFACE2__;
    --text: __TEXT__;
    --muted: __MUTED__;
    --border: __BORDER__;
    --teal: __TEAL__;
    --teal-hover: __TEAL_HOVER__;
    --sidebar: __SIDEBAR__;
    --hero1: __HERO1__;
    --hero2: __HERO2__;
}

html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

.stApp {
    background: var(--bg);
    color: var(--text);
}

/* Main page spacing */

.block-container {
    max-width: 1500px;
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
}

/* Streamlit toolbar */

/* Hide the three-dot Main Menu where supported. */
[data-testid="stMainMenu"] {
    display: none !important;
}

/* Keep the Deploy control visible and readable. */
[data-testid="stDeployButton"] {
    display: flex !important;
    visibility: visible !important;
    opacity: 1 !important;
}

[data-testid="stDeployButton"] button {
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    background: var(--surface) !important;
}

/* Headings */

h1, h2, h3, h4 {
    color: var(--text) !important;
    font-weight: 750;
    letter-spacing: -0.4px;
    line-height: 1.45 !important;
    overflow-wrap: break-word;
    padding-top: 4px;
    padding-bottom: 4px;
}

h1 a, h2 a, h3 a, h4 a {
    display: none !important;
}

.main-title {
    font-size: clamp(25px, 3vw, 36px);
    font-weight: 800;
    color: var(--text);
    letter-spacing: -1px;
    line-height: 1.3;
    overflow-wrap: break-word;
}

.subtitle {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
    margin-top: 8px;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: var(--sidebar);
    min-width: 270px;
}

[data-testid="stSidebar"] * {
    color: #E7EEF8;
}

[data-testid="stSidebar"] hr {
    border-color: #35445A;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    line-height: 1.65;
    overflow-wrap: anywhere;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    padding: 9px 10px;
    border-radius: 9px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #253852;
}

/* Hero */

.hero {
    background: linear-gradient(120deg, var(--hero1) 0%, var(--hero2) 100%);
    padding: clamp(24px, 4vw, 40px);
    border-radius: 20px;
    color: white;
    margin: 24px 0 28px 0;
    box-shadow: 0 10px 28px rgba(16, 27, 45, 0.15);
}

.hero h2 {
    color: white !important;
    font-size: clamp(23px, 3vw, 33px);
    line-height: 1.35;
    margin: 0 0 12px 0;
}

.hero p {
    color: #D6F4ED !important;
    font-size: 15px;
    line-height: 1.8;
    margin: 0;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 19px 20px;
    box-shadow: 0 4px 16px rgba(16, 27, 45, 0.045);
    min-width: 0;
    overflow: hidden;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] * {
    color: var(--muted) !important;
    font-weight: 600;
    white-space: normal !important;
    overflow-wrap: break-word;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] * {
    color: var(--teal) !important;
    font-weight: 800;
    font-size: clamp(22px, 2.5vw, 32px);
    overflow-wrap: anywhere;
}

/* Information cards */

.info-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px;
    min-height: 160px;
    height: 100%;
    box-shadow: 0 4px 16px rgba(16, 27, 45, 0.04);
    overflow-wrap: break-word;
}

.info-card h4 {
    color: var(--teal) !important;
    font-size: 18px;
    line-height: 1.45;
    margin: 0 0 12px 0;
}

.info-card p {
    color: var(--muted) !important;
    font-size: 14px;
    line-height: 1.8;
    margin: 0;
}

/* Layout */

[data-testid="stHorizontalBlock"] {
    gap: 16px;
}

[data-testid="column"] {
    min-width: 0;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: var(--teal);
    color: white !important;
    border: 1px solid var(--teal);
    border-radius: 9px;
    padding: 10px 18px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: var(--teal-hover);
    color: white !important;
    border-color: var(--teal-hover);
}

/* Data tables */

[data-testid="stDataFrame"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
}

/* Charts */

[data-testid="stPlotlyChart"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 9px;
}

/* Alerts */

[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */

.footer {
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.9;
    padding: 35px 10px 10px 10px;
}

/* Text wrapping */

p, li, label, span {
    overflow-wrap: break-word;
}

[data-testid="stMarkdownContainer"] {
    overflow-wrap: break-word;
    word-break: normal;
}

/* Responsive layout */

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .info-card {
        min-height: auto;
    }

    .hero {
        padding: 22px;
    }
}
"""

for key, value in {
    "__BG__": THEME["bg"],
    "__SURFACE__": THEME["surface"],
    "__SURFACE2__": THEME["surface2"],
    "__TEXT__": THEME["text"],
    "__MUTED__": THEME["muted"],
    "__BORDER__": THEME["border"],
    "__TEAL__": THEME["teal"],
    "__TEAL_HOVER__": THEME["teal_hover"],
    "__SIDEBAR__": THEME["sidebar"],
    "__HERO1__": THEME["hero1"],
    "__HERO2__": THEME["hero2"],
}.items():
    CSS = CSS.replace(key, value)

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


# ---------------- DATA LOADING FUNCTIONS ------------------

def load_csv(path):
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
    return pd.DataFrame()


def load_json(path):
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
    return {}


def latest_file(folder, pattern):
    files = list(folder.glob(pattern)) if folder.exists() else []
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def get_number(data, keys, default):
    for key in keys:
        value = data.get(key)
        if value is not None:
            try:
                return float(value)
            except (ValueError, TypeError):
                continue
    return default


def page_header(title, description):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True,
    )


def section(title):
    st.markdown(f"### {title}")


def style_chart(fig, height=None):
    fig.update_layout(
        paper_bgcolor=THEME["chart_bg"],
        plot_bgcolor=THEME["chart_bg"],
        font=dict(
            family="Inter",
            color=THEME["text"],
        ),
        margin=dict(l=20, r=20, t=55, b=35),
        legend_title_text="",
    )

    fig.update_xaxes(
        gridcolor=THEME["grid"],
        zerolinecolor=THEME["grid"],
    )

    fig.update_yaxes(
        gridcolor=THEME["grid"],
        zerolinecolor=THEME["grid"],
    )

    if height:
        fig.update_layout(height=height)

    return fig


def find_column(df, candidates):
    for candidate in candidates:
        for col in df.columns:
            if str(col).strip().lower() == candidate.lower():
                return col
    return None



# ---------------- THEME CONTROL ----------------

st.write("")

theme_left, theme_right = st.columns([7, 1])

with theme_right:
    button_label = "☀️ Light mode" if DARK else "🌙 Dark mode"

    if st.button(
        button_label,
        key="theme_switch",
        use_container_width=True,
    ):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.write("")



# ---------------- LOAD PROJECT REPORTS ---------------------

test_summary = load_json(TEST_DIR / "rf06_test_summary.json")
test_report = load_csv(TEST_DIR / "rf06_test_classification_report.csv")
test_confusion = load_csv(TEST_DIR / "rf06_test_confusion_matrix.csv")

rf06_importance = load_csv(RF06_DIR / "rf06_feature_importance.csv")
rf07_errors = load_csv(RF07_DIR / "rf07_class_error_analysis.csv")
rf07_pairs = load_csv(RF07_DIR / "rf07_confusion_pairs.csv")

# RF-10 to RF-13 research analysis reports
rf10_shift = load_csv(RF10_DIR / "rf10_distribution_shift_summary.csv")
rf10_classwise = load_csv(RF10_DIR / "rf10_classwise_distribution_shift.csv")
rf11b_shift = load_csv(RF11B_DIR / "rf11b_importance_weighted_shift.csv")
rf12_shift = load_csv(RF12_DIR / "rf12_classwise_weighted_shift.csv")
rf13_analysis = load_csv(RF13_DIR / "rf13_correct_vs_incorrect_analysis.csv")
rf13_summary = load_csv(RF13_DIR / "rf13_class_summary.csv")

batch_summary_file = latest_file(
    RF08_DIR, "rf08_batch_summary_*.json"
)
batch_prediction_file = latest_file(
    RF08_DIR, "rf08_batch_predictions_*.csv"
)

batch_summary = (
    load_json(batch_summary_file) if batch_summary_file else {}
)

batch_predictions = (
    load_csv(batch_prediction_file)
    if batch_prediction_file else pd.DataFrame()
)

accuracy = get_number(
    test_summary, ["accuracy", "test_accuracy"], 0.745283
)

macro_f1 = get_number(
    test_summary, ["macro_f1", "test_macro_f1"], 0.742116
)

weighted_f1 = get_number(
    test_summary, ["weighted_f1", "test_weighted_f1"], 0.744171
)

test_fields = int(get_number(
    test_summary, ["test_fields", "n_test", "test_size"], 25385
))


# ---------------- SIDEBAR NAVIGATION -----------------------

with st.sidebar:
    st.markdown("# 🌱 CropIntelligence")
    st.caption("AGRICULTURAL AI RESEARCH PLATFORM")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Model Performance",
            "Batch Predictions",
            "Error Analysis",
            "Feature Intelligence",
            "Research & Methodology",
            "Cross-Region Research",
        ],
    )

    st.divider()

    st.markdown("### MODEL INFORMATION")
    st.markdown("**Model:** RF-06B")
    st.markdown("**Algorithm:** Random Forest")
    st.markdown("**Selected features:** 105")
    st.markdown("**Crop classes:** 6")

    st.divider()
    st.caption("BreizhCrops · Sentinel-2")
    st.caption("Research prototype · 2026")


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Agricultural Intelligence",
        "Satellite-powered crop classification, model analytics and research insights",
    )

    st.markdown("""
    <div class="hero">
        <h2>Turning satellite observations into crop intelligence.</h2>
        <p>
        An agricultural AI research platform using Sentinel-2
        time-series observations and machine learning to classify
        six crop categories.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section("Model performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Accuracy", f"{accuracy:.2%}")
    c2.metric("Macro F1-score", f"{macro_f1:.2%}")
    c3.metric("Weighted F1-score", f"{weighted_f1:.2%}")
    c4.metric("Test Fields", f"{test_fields:,}")

    st.write("")

    section("Research configuration")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
        <h4>🛰️ Satellite intelligence</h4>
        <p>
        Dataset: BreizhCrops<br>
        Sensor: Sentinel-2<br>
        Region: frh01<br>
        Year: 2017 · Level: L2A
        </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
        <h4>🧠 Machine learning</h4>
        <p>
        Algorithm: Random Forest<br>
        Selected experiment: RF-06B<br>
        Class weighting: Balanced<br>
        Selected features: 105
        </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
        <h4>🌾 Crop classification</h4>
        <p>
        Six crop categories<br>
        Spectral and temporal features<br>
        Single-field inference<br>
        Batch prediction pipeline
        </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    section("Supported crop categories")

    crop_cols = st.columns(3)

    for i, crop in enumerate(CROPS):
        with crop_cols[i % 3]:
            st.markdown(f"**{CROP_ICONS[i]} {crop.title()}**")

    st.write("")
    section("Platform capabilities")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        - Satellite time-series feature extraction
        - Six-class crop classification
        - Single-field prediction pipeline
        """)

    with c2:
        st.markdown("""
        - Batch crop prediction
        - Model evaluation and error analysis
        - Feature importance analysis
        """)

    st.info(
        "The test metrics shown here belong to the RF-06 reserved test "
        "evaluation. The RF-08 demonstration batch is reported separately."
    )


# ============================================================
# PAGE 2 — MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    page_header(
        "Model Performance",
        "RF-06B evaluation on the reserved test partition",
    )

    st.info(
        "The reserved test partition had also been evaluated historically "
        "during RF-04. This historical exposure must be disclosed in "
        "research publications. No RF-06 tuning was performed on this test set."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Accuracy", f"{accuracy:.2%}")
    c2.metric("Macro F1-score", f"{macro_f1:.2%}")
    c3.metric("Weighted F1-score", f"{weighted_f1:.2%}")

    st.write("")

    if not test_report.empty:

        section("Classification report")

        st.dataframe(
            test_report,
            use_container_width=True,
            hide_index=True,
        )

        class_col = find_column(
            test_report, ["class", "crop", "label"]
        )

        f1_col = find_column(
            test_report, ["f1-score", "f1_score"]
        )

        if f1_col:

            chart_data = test_report.copy()

            if class_col is None:
                class_col = chart_data.columns[0]

            chart_data[class_col] = chart_data[class_col].astype(str)

            chart_data = chart_data[
                chart_data[class_col].str.lower().isin(CROPS)
            ]

            if not chart_data.empty:

                fig = px.bar(
                    chart_data,
                    x=class_col,
                    y=f1_col,
                    text_auto=".1%",
                    color=f1_col,
                    color_continuous_scale="Teal",
                    range_y=[0, 1],
                    title="F1-score by crop category",
                )

                fig.update_layout(
                    xaxis_title="",
                    yaxis_title="F1-score",
                )

                st.plotly_chart(
                    style_chart(fig, 430),
                    use_container_width=True,
                )

    else:
        st.warning("Test classification report not found.")

    if not test_confusion.empty:

        section("Confusion matrix")

        matrix = test_confusion.copy()

        if matrix.shape[1] > 1:

            first_col = matrix.columns[0]
            matrix = matrix.set_index(first_col)
            matrix.index = matrix.index.astype(str)

            fig = px.imshow(
                matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Teal",
                labels={
                    "x": "Predicted crop",
                    "y": "Actual crop",
                    "color": "Fields",
                },
                title="RF-06 test confusion matrix",
            )

            st.plotly_chart(
                style_chart(fig, 550),
                use_container_width=True,
            )

    else:
        st.warning("Test confusion matrix not found.")


# ============================================================
# PAGE 3 — BATCH PREDICTIONS
# ============================================================

elif page == "Batch Predictions":

    page_header(
        "Batch Prediction Intelligence",
        "Review the latest RF-08 crop prediction results",
    )

    if batch_summary:

        total = int(get_number(
            batch_summary,
            ["requested_fields", "total_fields", "requested"],
            100,
        ))

        successful = int(get_number(
            batch_summary,
            ["successful_predictions", "successful_fields", "success"],
            100,
        ))

        failed = int(get_number(
            batch_summary,
            ["failed_predictions", "failed_fields", "failed"],
            0,
        ))

        c1, c2, c3 = st.columns(3)

        c1.metric("Requested fields", f"{total:,}")
        c2.metric("Successful predictions", f"{successful:,}")
        c3.metric("Failed predictions", f"{failed:,}")

        batch_accuracy = get_number(
            batch_summary, ["accuracy"], None
        )

        batch_macro = get_number(
            batch_summary, ["macro_f1"], None
        )

        if batch_accuracy is not None:
            st.metric(
                "Demonstration batch accuracy",
                f"{batch_accuracy:.2%}",
            )

        if batch_macro is not None:
            st.metric(
                "Demonstration batch Macro F1",
                f"{batch_macro:.2%}",
            )

        st.warning(
            "The RF-08 batch contains 100 demonstration fields. "
            "It is not an independent test evaluation. Some fields may "
            "have appeared in model training."
        )

    else:
        st.warning("RF-08 batch summary file was not found.")

    if not batch_predictions.empty:

        section("Prediction records")

        st.dataframe(
            batch_predictions,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = batch_predictions.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇ Download prediction CSV",
            data=csv_data,
            file_name="cropintelligence_batch_predictions.csv",
            mime="text/csv",
        )

        prediction_col = find_column(
            batch_predictions,
            [
                "predicted_crop",
                "predicted_class",
                "prediction",
                "predicted_label",
                "predicted_class_name",
            ],
        )

        if prediction_col:

            section("Predicted crop distribution")

            counts = (
                batch_predictions[prediction_col]
                .astype(str)
                .value_counts()
                .rename_axis("Crop")
                .reset_index(name="Fields")
            )

            fig = px.pie(
                counts,
                names="Crop",
                values="Fields",
                hole=0.52,
                title="Distribution of predicted crop categories",
                color_discrete_sequence=px.colors.sequential.Teal,
            )

            st.plotly_chart(
                style_chart(fig, 440),
                use_container_width=True,
            )

        else:
            st.info(
                "The prediction CSV was loaded. Its crop column name "
                "was not automatically recognized for the distribution chart."
            )

    else:
        st.warning("RF-08 batch prediction CSV was not found.")


# ============================================================
# PAGE 4 — ERROR ANALYSIS
# ============================================================

elif page == "Error Analysis":

    page_header(
        "Model Error Analysis",
        "Investigating crop confusions and classification limitations",
    )

    if not rf07_errors.empty:

        section("Class-wise error analysis")

        st.dataframe(
            rf07_errors,
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.warning("RF-07 class error report not found.")

    if not rf07_pairs.empty:

        section("Major confusion pairs")

        st.dataframe(
            rf07_pairs,
            use_container_width=True,
            hide_index=True,
        )

        actual_col = find_column(
            rf07_pairs,
            ["actual_class", "true_class", "actual", "true_label"],
        )

        predicted_col = find_column(
            rf07_pairs,
            ["predicted_class", "predicted", "predicted_label"],
        )

        count_col = find_column(
            rf07_pairs,
            ["count", "errors", "n_errors", "number_of_errors"],
        )

        if actual_col and predicted_col and count_col:

            fig = px.bar(
                rf07_pairs.head(10),
                x=count_col,
                y=actual_col,
                color=predicted_col,
                orientation="h",
                title="Most frequent crop confusion pairs",
                barmode="group",
            )

            st.plotly_chart(
                style_chart(fig, 480),
                use_container_width=True,
            )

    st.write("")

    section("Important research findings")

    st.markdown("""
    **Meadow classification remains a major challenge.**

    The RF-07 analysis found substantial confusion between permanent
    and temporary meadows.

    **Barley and wheat also show notable confusion.**

    These observations motivate investigation of seasonal patterns,
    spectral signatures and temporal separability using training and
    validation data.

    Test data should not be repeatedly used for model tuning.
    """)


# ============================================================
# PAGE 5 — FEATURE INTELLIGENCE
# ============================================================

elif page == "Feature Intelligence":

    page_header(
        "Feature Intelligence",
        "Understanding the spectral and temporal features used by RF-06B",
    )

    if not rf06_importance.empty:

        feature_col = find_column(
            rf06_importance,
            ["feature", "feature_name", "variable"],
        )

        importance_col = find_column(
            rf06_importance,
            ["impurity_importance", "importance", "feature_importance", "mean_importance"],
        )

        if feature_col and importance_col:

            section("Feature importance analysis")

            top_n = st.slider(
                "Number of features",
                min_value=5,
                max_value=max(5, min(30, len(rf06_importance))),
                value=max(5, min(15, len(rf06_importance))),
            )

            top = rf06_importance.sort_values(
                importance_col,
                ascending=False,
            ).head(top_n)

            chart_data = top.sort_values(importance_col)

            fig = px.bar(
                chart_data,
                x=importance_col,
                y=feature_col,
                orientation="h",
                color=importance_col,
                color_continuous_scale="Teal",
                title=f"Top {top_n} important features",
            )

            fig.update_layout(
                xaxis_title="Feature importance",
                yaxis_title="",
            )

            st.plotly_chart(
                style_chart(fig, max(450, top_n * 28)),
                use_container_width=True,
            )

            st.markdown("### Feature importance table")

            st.dataframe(
                top,
                use_container_width=True,
                hide_index=True,
            )

        else:
            st.warning(
                "The feature importance CSV was found, but its columns "
                "could not be identified automatically."
            )

    else:
        st.warning("RF-06 feature importance report not found.")

    st.write("")

    section("Scientific interpretation")

    st.markdown("""
    Feature importance describes the relative contribution of features
    to the trained Random Forest's impurity-based splits.

    It does not establish causation or prove that a feature independently
    determines a crop category.

    Spectral and temporal indicators should be interpreted in the context
    of the dataset, region, acquisition period and model design.
    """)


# ============================================================
# PAGE 6 — RESEARCH AND METHODOLOGY
# ============================================================

elif page == "Research & Methodology":

    page_header(
        "Research & Methodology",
        "Dataset, model development, evaluation strategy and limitations",
    )

    section("Dataset information")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-card">
        <h4>🛰️ BreizhCrops</h4>
        <p>
        Satellite: Sentinel-2<br>
        Product: Level-2A<br>
        Region: frh01<br>
        Year: 2017
        </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
        <h4>🌱 Classification task</h4>
        <p>
        Selected fields: 177,684<br>
        Crop classes: 6<br>
        Selected features: 105<br>
        Algorithm: Random Forest
        </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    section("Experiment development history")

    experiments = [
        ("RF-01", "Global spectral baseline"),
        ("RF-02", "Seasonal and vegetation features"),
        ("RF-03", "Feature ablation experiments"),
        ("RF-04", "Validation-based model selection"),
        ("RF-05", "Temporal feature improvement"),
        ("RF-06", "Class weighting and feature experiments"),
        ("RF-07", "Test error analysis"),
        ("RF-08", "Single-field and batch inference"),
        ("RF-09", "FRH02 external generalization and error analysis"),
        ("RF-10", "Cross-region feature distribution shift analysis"),
        ("RF-11B", "RF-06 importance-weighted domain-shift analysis"),
        ("RF-12", "Class-wise importance-weighted shift analysis"),
        ("RF-13", "Correct-versus-incorrect feature analysis"),
    ]

    for code, description in experiments:
        st.markdown(f"**{code}** — {description}")

    st.write("")

    section("Evaluation protocol")

    st.markdown("""
    The RF-06 model was selected using validation Macro F1.
    The selected model was refitted using training plus validation data.
    The reserved test partition was then evaluated.

    The reserved test partition had historical evaluation exposure
    during RF-04. This limitation must be transparently reported in
    research documents and publications.

    No RF-06 feature selection or model tuning was performed using
    the reserved test partition.
    """)

    st.write("")

    section("Research limitations and future work")

    st.markdown("""
    - Improve separation between permanent and temporary meadows.
    - Investigate barley and wheat classification errors.
    - Study probability calibration and prediction uncertainty.
    - Explore temporal deep-learning architectures.
    - Evaluate generalization across independent regions and years.
    - Develop a more comprehensive agricultural prediction workflow.
    """)


# ============================================================
# PAGE 7 — CROSS-REGION RESEARCH (RF-10 TO RF-13)
# ============================================================

elif page == "Cross-Region Research":

    page_header(
        "Cross-Region Research Intelligence",
        "Feature distribution shift, model-importance exposure and "
        "error-conditioned analysis across FRH01 and FRH02",
    )

    st.info(
        "These analyses compare FRH01 and FRH02 for the 2017 BreizhCrops "
        "Sentinel-2 L2A dataset. They describe distribution differences "
        "and associations; they do not establish causality or broad "
        "generalization across all regions or years."
    )

    # ---------------- RF-10: GLOBAL DISTRIBUTION SHIFT ----------------
    section("RF-10 · Cross-region feature distribution shift")

    if not rf10_shift.empty:
        smd_col = find_column(
            rf10_shift, ["absolute_smd", "standardized_mean_difference"]
        )
        feature_col = find_column(rf10_shift, ["feature", "feature_name"])
        ks_col = find_column(rf10_shift, ["ks_statistic"])

        if smd_col and feature_col:
            global_shift = rf10_shift.copy()
            global_shift[smd_col] = pd.to_numeric(
                global_shift[smd_col], errors="coerce"
            )
            global_shift = global_shift.dropna(subset=[smd_col])
            global_shift = global_shift.sort_values(
                smd_col, ascending=False
            ).head(15).sort_values(smd_col)

            fig = px.bar(
                global_shift,
                x=smd_col,
                y=feature_col,
                orientation="h",
                color=smd_col,
                color_continuous_scale="Teal",
                title="Top 15 global feature shifts by absolute SMD",
                labels={smd_col: "Absolute standardized mean difference",
                        feature_col: "Feature"},
            )
            st.plotly_chart(
                style_chart(fig, max(440, len(global_shift) * 30)),
                use_container_width=True,
            )

        display_cols = [
            c for c in [
                "feature", "frh01_mean", "frh02_mean",
                "standardized_mean_difference", "absolute_smd",
                "ks_statistic", "shift_category",
            ] if c in rf10_shift.columns
        ]
        st.markdown("**Global distribution-shift results**")
        st.dataframe(
            rf10_shift.sort_values(
                "absolute_smd", ascending=False
            ) if "absolute_smd" in rf10_shift.columns else rf10_shift,
            use_container_width=True,
            hide_index=True,
            column_order=display_cols if display_cols else None,
        )
        if ks_col:
            st.caption(
                "SMD summarizes standardized mean differences; the "
                "Kolmogorov–Smirnov statistic captures distributional "
                "separation beyond the mean."
            )
    else:
        st.warning("RF-10 global distribution-shift report was not found.")

    if not rf10_classwise.empty:
        section("RF-10 · Class-wise distribution shift")
        class_col = find_column(rf10_classwise, ["class_name"])
        class_options = (
            sorted(rf10_classwise[class_col].dropna().astype(str).unique())
            if class_col else []
        )
        if class_options:
            selected_rf10_class = st.selectbox(
                "Crop class for RF-10 inspection",
                class_options,
                key="rf10_class_filter",
            )
            class_view = rf10_classwise[
                rf10_classwise[class_col].astype(str) == selected_rf10_class
            ].copy()
            rank_col = find_column(class_view, ["absolute_smd"])
            if rank_col:
                class_view[rank_col] = pd.to_numeric(
                    class_view[rank_col], errors="coerce"
                )
                class_view = class_view.sort_values(
                    rank_col, ascending=False
                ).head(15)
            st.dataframe(
                class_view,
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.dataframe(
                rf10_classwise,
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    # ---------------- RF-11B: IMPORTANCE-WEIGHTED SHIFT ----------------
    section("RF-11B · Model-importance-weighted feature shift")

    if not rf11b_shift.empty:
        score_col = find_column(
            rf11b_shift, ["combined_shift_score"]
        )
        feature_col = find_column(rf11b_shift, ["feature"])
        if score_col and feature_col:
            weighted = rf11b_shift.copy()
            weighted[score_col] = pd.to_numeric(
                weighted[score_col], errors="coerce"
            )
            weighted = weighted.dropna(subset=[score_col])
            weighted = weighted.sort_values(
                score_col, ascending=False
            ).head(15).sort_values(score_col)
            fig = px.bar(
                weighted,
                x=score_col,
                y=feature_col,
                orientation="h",
                color=score_col,
                color_continuous_scale="Teal",
                title="Top 15 RF-06 importance-weighted shift scores",
                labels={score_col: "Combined shift score",
                        feature_col: "Feature"},
            )
            st.plotly_chart(
                style_chart(fig, max(440, len(weighted) * 30)),
                use_container_width=True,
            )
        st.dataframe(
            rf11b_shift.sort_values(
                score_col, ascending=False
            ) if score_col else rf11b_shift,
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "The combined score is an exploratory ranking that combines "
            "normalized RF-06 feature importance with normalized SMD and "
            "KS shift measures. It is not a causal or validated risk score."
        )
    else:
        st.warning("RF-11B importance-weighted shift report was not found.")

    st.divider()

    # ---------------- RF-12: CLASS-WISE WEIGHTED SHIFT ----------------
    section("RF-12 · Class-wise importance-weighted shift")

    if not rf12_shift.empty:
        class_col = find_column(rf12_shift, ["class_name"])
        score_col = find_column(
            rf12_shift, ["class_weighted_shift_score"]
        )
        feature_col = find_column(rf12_shift, ["feature"])

        class_options = (
            sorted(rf12_shift[class_col].dropna().astype(str).unique())
            if class_col else []
        )
        if class_options:
            selected_rf12_class = st.selectbox(
                "Crop class for RF-12 ranking",
                class_options,
                key="rf12_class_filter",
            )
            class_view = rf12_shift[
                rf12_shift[class_col].astype(str) == selected_rf12_class
            ].copy()
            if score_col:
                class_view[score_col] = pd.to_numeric(
                    class_view[score_col], errors="coerce"
                )
                class_view = class_view.sort_values(
                    score_col, ascending=False
                ).head(15)
            if score_col and feature_col and not class_view.empty:
                chart_view = class_view.sort_values(score_col)
                fig = px.bar(
                    chart_view,
                    x=score_col,
                    y=feature_col,
                    orientation="h",
                    color=score_col,
                    color_continuous_scale="Teal",
                    title=f"Top weighted-shift features · {selected_rf12_class}",
                    labels={score_col: "Class-weighted shift score",
                            feature_col: "Feature"},
                )
                st.plotly_chart(
                    style_chart(fig, max(430, len(chart_view) * 30)),
                    use_container_width=True,
                )
            st.dataframe(
                class_view,
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "RF-12 scores are normalized within each class. Compare "
                "SMD and KS statistics—not the score magnitude—when "
                "comparing distribution shift between different classes."
            )
        else:
            st.dataframe(
                rf12_shift,
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.warning("RF-12 class-wise weighted-shift report was not found.")

    st.divider()

    # ---------------- RF-13: ERROR-CONDITIONED FEATURE ANALYSIS --------
    section("RF-13 · Correct-versus-incorrect feature analysis")

    if not rf13_summary.empty:
        class_col = find_column(
            rf13_summary, ["actual_class", "class_name"]
        )
        error_col = find_column(
            rf13_summary, ["population_error_rate"]
        )
        fields_col = find_column(
            rf13_summary, ["population_fields"]
        )
        top_feature_col = find_column(
            rf13_summary, ["top_1_feature"]
        )
        top_smd_col = find_column(
            rf13_summary, ["top_1_absolute_smd"]
        )

        summary_cols = st.columns(3)
        if error_col:
            error_values = pd.to_numeric(
                rf13_summary[error_col], errors="coerce"
            )
            if error_values.notna().any():
                summary_cols[0].metric(
                    "Mean class error rate",
                    f"{error_values.mean():.2%}",
                )
        if fields_col:
            field_values = pd.to_numeric(
                rf13_summary[fields_col], errors="coerce"
            )
            if field_values.notna().any():
                summary_cols[1].metric(
                    "FRH02 population fields",
                    f"{int(field_values.sum()):,}",
                )
        summary_cols[2].metric(
            "Class groups analyzed",
            f"{len(rf13_summary):,}",
        )

        st.markdown("**Population error summary by actual class**")
        st.dataframe(
            rf13_summary,
            use_container_width=True,
            hide_index=True,
        )

        if class_col and error_col:
            error_chart = rf13_summary[[class_col, error_col]].copy()
            error_chart[error_col] = pd.to_numeric(
                error_chart[error_col], errors="coerce"
            )
            error_chart = error_chart.dropna(subset=[error_col])
            fig = px.bar(
                error_chart,
                x=class_col,
                y=error_col,
                color=error_col,
                color_continuous_scale="Teal",
                range_y=[0, 1],
                title="FRH02 population error rate by actual class",
                labels={class_col: "Actual crop class",
                        error_col: "Population error rate"},
            )
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(
                style_chart(fig, 420),
                use_container_width=True,
            )
    else:
        st.warning("RF-13 class summary report was not found.")

    if not rf13_analysis.empty:
        class_col = find_column(
            rf13_analysis, ["actual_class", "class_name"]
        )
        feature_col = find_column(rf13_analysis, ["feature"])
        smd_col = find_column(rf13_analysis, ["absolute_smd"])
        mean_diff_col = find_column(
            rf13_analysis,
            ["mean_difference_incorrect_minus_correct"],
        )

        class_options = (
            sorted(rf13_analysis[class_col].dropna().astype(str).unique())
            if class_col else []
        )
        if class_options:
            selected_rf13_class = st.selectbox(
                "Crop class for RF-13 error-conditioned analysis",
                class_options,
                key="rf13_class_filter",
            )
            error_view = rf13_analysis[
                rf13_analysis[class_col].astype(str) == selected_rf13_class
            ].copy()
            if smd_col:
                error_view[smd_col] = pd.to_numeric(
                    error_view[smd_col], errors="coerce"
                )
                error_view = error_view.sort_values(
                    smd_col, ascending=False
                ).head(15)
            if smd_col and feature_col and not error_view.empty:
                chart_view = error_view.sort_values(smd_col)
                fig = px.bar(
                    chart_view,
                    x=smd_col,
                    y=feature_col,
                    orientation="h",
                    color=smd_col,
                    color_continuous_scale="Teal",
                    title=(
                        "Features with largest correct/incorrect "
                        f"separation · {selected_rf13_class}"
                    ),
                    labels={smd_col: "Absolute SMD",
                            feature_col: "Feature"},
                )
                st.plotly_chart(
                    style_chart(fig, max(430, len(chart_view) * 30)),
                    use_container_width=True,
                )
            display_cols = [
                c for c in [
                    "feature", "correct_count", "incorrect_count",
                    "correct_mean", "incorrect_mean",
                    "mean_difference_incorrect_minus_correct",
                    "standardized_mean_difference", "absolute_smd",
                    "ks_statistic", "ks_p_value",
                ] if c in error_view.columns
            ]
            st.dataframe(
                error_view,
                use_container_width=True,
                hide_index=True,
                column_order=display_cols if display_cols else None,
            )
            st.caption(
                "RF-13 independently samples correct and incorrect fields "
                "for feature comparison. These balanced samples are for "
                "diagnostic analysis, not population error-probability "
                "estimation. Associations do not establish causation."
            )
        else:
            st.dataframe(
                rf13_analysis,
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.warning("RF-13 correct-versus-incorrect analysis was not found.")

    st.divider()
    section("Interpretation and scope")
    st.markdown("""
    - RF-10 measures feature-distribution differences between FRH01 and FRH02.
    - RF-11B combines RF-06 feature importance with global distribution-shift
      measures to prioritize features for inspection.
    - RF-12 performs a corresponding class-wise analysis; its weighted scores
      are normalized within each class.
    - RF-13 compares feature distributions for correctly and incorrectly
      classified FRH02 fields within each actual class.
    - The regional comparison covers two regions in one year and one sensor
      product. It does not establish generalization to other years, sensors,
      or geographic regions.
    """)


# ---------------- FOOTER -----------------------------------

st.markdown("""
<div class="footer">
    <b>🌱 CropIntelligence</b><br>
    Agricultural AI Research & Analytics Platform<br>
    BreizhCrops · Sentinel-2 · Random Forest · RF-06B<br>
    Research prototype — predictions should be interpreted
    with appropriate validation.
</div>
""", unsafe_allow_html=True)
