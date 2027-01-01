"""
app.py
------
Streamlit web dashboard for the AI-Based Student Performance Prediction System.

Run this app from the project root folder:
    streamlit run app.py
"""

from datetime import datetime
import html
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.preprocessing import (
    CLASS_LABELS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_dataset,
    load_dataset,
    validate_student_input,
)
from utils.supabase_client import (
    fetch_student_predictions,
    is_supabase_configured,
    save_student_prediction,
)

# File paths relative to this script so the app works from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "students.csv"
MODEL_PATH = PROJECT_ROOT / "model.pkl"

NAV_OPTIONS = [
    "Home Dashboard",
    "Predict Performance",
    "Data Visualizations",
    "Prediction History",
]

# Consistent blue-and-white color palette with clear status colors
CATEGORY_COLORS = {
    "Needs Support": "#DC2626",       # Soft crimson for attention
    "On Track": "#2563EB",            # Royal blue
    "Strong Performance": "#059669",  # Emerald green
}

CATEGORY_BG = {
    "Needs Support": "#FEF2F2",
    "On Track": "#EFF6FF",
    "Strong Performance": "#ECFDF5",
}

CATEGORY_BADGE = {
    "Needs Support": "Needs Extra Attention",
    "On Track": "Steady Progress",
    "Strong Performance": "Doing Very Well",
}

CATEGORY_DESCRIPTIONS = {
    "Needs Support": (
        "This profile suggests the student may benefit from extra academic support, "
        "regular revision schedules, and closer attendance follow-up."
    ),
    "On Track": (
        "This profile suggests steady academic progress. Consistent daily study and "
        "stronger attendance can help move toward even higher performance."
    ),
    "Strong Performance": (
        "This profile reflects strong study habits, attendance, and prior marks. "
        "Maintaining consistency and practicing challenging topics can sustain this level."
    ),
}

STUDY_TIPS = {
    "Needs Support": [
        "Build a manageable daily study routine starting with 1–2 focused extra hours.",
        "Prioritize attending lectures regularly to avoid missing core topics.",
        "Review fundamentals from previous exams and seek mentor or peer help early.",
    ],
    "On Track": [
        "Use short weekly self-quizzes to turn steady study time into higher exam marks.",
        "Target any weak subject chapters before internal assessments begin.",
        "Keep attendance above 85% to stay comfortably aligned with class progress.",
    ],
    "Strong Performance": [
        "Maintain balanced study routines to avoid burnout before final exams.",
        "Practice previous-year papers and application-based problems for mastery.",
        "Consider mentoring classmates—teaching reinforces your own understanding.",
    ],
}

FEATURE_LABELS = {
    "study_hours": "Study Hours / Day",
    "attendance_percentage": "Attendance (%)",
    "previous_marks": "Previous Marks (%)",
}

# One-click sample profiles for easy beginner demos & presentations
SAMPLE_PROFILES = {
    "low": {
        "name": "Riya Patel",
        "study_hours": 1.0,
        "attendance": 45,
        "marks": 35,
    },
    "avg": {
        "name": "Kabir Verma",
        "study_hours": 4.5,
        "attendance": 75,
        "marks": 68,
    },
    "high": {
        "name": "Aarav Sharma",
        "study_hours": 8.5,
        "attendance": 95,
        "marks": 92,
    },
}


def apply_custom_theme() -> None:
    """Apply a clean, beginner-friendly blue-and-white CSS theme."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #F8FAFC;
                color: #0F172A;
            }
            section[data-testid="stSidebar"] {
                background-color: #1E3A8A;
            }
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3,
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {
                color: #F8FAFC !important;
            }
            section[data-testid="stSidebar"] hr {
                border-color: rgba(255, 255, 255, 0.25);
            }
            .sidebar-tip {
                background-color: rgba(255, 255, 255, 0.12);
                border: 1px solid rgba(255, 255, 255, 0.22);
                border-radius: 10px;
                padding: 0.75rem 0.9rem;
                font-size: 0.85rem;
                line-height: 1.45;
                color: #EFF6FF;
                margin-top: 0.5rem;
            }
            .hero-card {
                background: linear-gradient(135deg, #1E40AF 0%, #2563EB 60%, #3B82F6 100%);
                color: #FFFFFF;
                padding: 1.65rem 1.9rem;
                border-radius: 16px;
                margin-bottom: 1.15rem;
                box-shadow: 0 8px 20px rgba(37, 99, 235, 0.16);
            }
            .hero-card h1 {
                margin: 0 0 0.45rem 0;
                font-size: 1.85rem;
                font-weight: 700;
                color: #FFFFFF;
            }
            .hero-card p {
                margin: 0;
                font-size: 1rem;
                color: #DBEAFE;
                line-height: 1.5;
            }
            .step-card {
                background-color: #FFFFFF;
                border: 1px solid #DBEAFE;
                border-radius: 12px;
                padding: 1rem 1.15rem;
                height: 100%;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
            }
            .step-num {
                display: inline-block;
                background-color: #EFF6FF;
                color: #1D4ED8;
                font-weight: 700;
                font-size: 0.78rem;
                padding: 0.2rem 0.55rem;
                border-radius: 999px;
                margin-bottom: 0.45rem;
            }
            .step-title {
                font-size: 1rem;
                font-weight: 700;
                color: #0F172A;
                margin-bottom: 0.25rem;
            }
            .step-desc {
                font-size: 0.88rem;
                color: #475569;
                line-height: 1.45;
                margin: 0;
            }
            .kpi-card {
                background-color: #FFFFFF;
                border: 1px solid #DBEAFE;
                border-top: 4px solid #2563EB;
                border-radius: 12px;
                padding: 1rem 1.15rem;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
                margin-bottom: 0.75rem;
            }
            .kpi-label {
                font-size: 0.8rem;
                font-weight: 700;
                color: #475569;
                text-transform: uppercase;
                letter-spacing: 0.04em;
            }
            .kpi-value {
                font-size: 1.7rem;
                font-weight: 700;
                color: #1E3A8A;
                margin-top: 0.2rem;
            }
            .kpi-sub {
                font-size: 0.8rem;
                color: #64748B;
                margin-top: 0.15rem;
            }
            .category-info-card {
                border-radius: 12px;
                padding: 0.95rem 1.1rem;
                border-width: 1px;
                border-style: solid;
                margin-bottom: 0.75rem;
            }
            .category-info-title {
                font-size: 1rem;
                font-weight: 700;
                margin-bottom: 0.25rem;
            }
            .category-info-text {
                font-size: 0.88rem;
                color: #334155;
                line-height: 1.45;
                margin: 0;
            }
            .section-card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 1.2rem 1.4rem;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
                margin-bottom: 1rem;
            }
            .result-card {
                border-radius: 14px;
                padding: 1.4rem 1.6rem;
                margin-top: 0.75rem;
                margin-bottom: 1rem;
                border-width: 1.5px;
                border-style: solid;
            }
            .result-pill {
                display: inline-block;
                font-size: 0.78rem;
                font-weight: 700;
                padding: 0.2rem 0.65rem;
                border-radius: 999px;
                color: #FFFFFF;
                margin-bottom: 0.45rem;
            }
            .result-category {
                font-size: 1.7rem;
                font-weight: 700;
                margin: 0.15rem 0 0.45rem 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def navigate_to(page_name: str) -> None:
    """Switch the active sidebar page cleanly from inside any button callback."""
    st.session_state["nav_page"] = page_name


@st.cache_data
def load_clean_data(csv_path: str) -> tuple[pd.DataFrame, dict]:
    """Load and clean the CSV dataset once and cache it for fast page switching."""
    raw_df = load_dataset(csv_path)
    return clean_dataset(raw_df)


@st.cache_resource
def load_model_bundle(model_path: str) -> dict:
    """Load the saved Joblib model bundle once when the app starts."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at: {path}. "
            "Run 'python train_model.py' first to create model.pkl."
        )

    bundle = joblib.load(path)
    required_keys = {"model", "feature_columns", "class_labels", "metrics"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ValueError(
            "The saved model.pkl file does not have the expected format. "
            "Re-run 'python train_model.py' to rebuild it."
        )
    return bundle


def kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a clean KPI metric card."""
    sub_html = f'<div class="kpi-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def create_confusion_matrix_figure(cm_array: np.ndarray, labels: list[str]) -> plt.Figure:
    """Create a clean blue Matplotlib heatmap for the confusion matrix."""
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(cm_array, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=9)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("What the Model Predicted", fontsize=10, fontweight="bold", color="#1E3A8A")
    ax.set_ylabel("Actual Category", fontsize=10, fontweight="bold", color="#1E3A8A")
    ax.set_title("Correct vs. Mixed-Up Predictions (Test Set)", fontsize=11, fontweight="bold", color="#0F172A", pad=12)

    threshold = cm_array.max() / 2.0 if cm_array.size else 0
    for row in range(cm_array.shape[0]):
        for col in range(cm_array.shape[1]):
            value = int(cm_array[row, col])
            text_color = "#FFFFFF" if value > threshold else "#0F172A"
            ax.text(col, row, str(value), ha="center", va="center", color=text_color, fontsize=11, fontweight="bold")

    fig.tight_layout()
    return fig


def build_feature_explanation(df: pd.DataFrame, cleaned_input: dict, predicted_label: str) -> list[str]:
    """Compare the student's inputs against dataset averages to give clear educational context."""
    notes = []
    for col in FEATURE_COLUMNS:
        student_val = cleaned_input[col]
        overall_avg = float(df[col].mean())
        cat_avg = float(df.loc[df[TARGET_COLUMN] == predicted_label, col].mean())
        friendly = FEATURE_LABELS[col]
        diff = student_val - overall_avg
        direction = "above" if diff >= 0 else "below"
        unit = " hrs" if col == "study_hours" else "%"
        notes.append(
            f"**{friendly}:** {student_val:g}{unit} — "
            f"**{abs(diff):.1f}{unit} {direction}** the overall average ({overall_avg:.1f}{unit}). "
            f"Typical '{predicted_label}' average: {cat_avg:.1f}{unit}."
        )
    return notes


def build_comparison_chart(df: pd.DataFrame, cleaned_input: dict) -> go.Figure:
    """Create a simple side-by-side chart comparing percentage metrics to dataset averages."""
    categories = ["Attendance (%)", "Previous Marks (%)"]
    student_vals = [cleaned_input["attendance_percentage"], cleaned_input["previous_marks"]]
    avg_vals = [round(float(df["attendance_percentage"].mean()), 1), round(float(df["previous_marks"].mean()), 1)]

    fig = go.Figure(
        data=[
            go.Bar(
                name="This Student",
                x=categories,
                y=student_vals,
                marker_color="#2563EB",
                text=[f"{v:g}%" for v in student_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Dataset Average",
                x=categories,
                y=avg_vals,
                marker_color="#93C5FD",
                text=[f"{v:.1f}%" for v in avg_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 112], title="Percentage (%)"),
        height=290,
        margin=dict(l=15, r=15, t=28, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def render_home_page(df: pd.DataFrame, bundle: dict) -> None:
    """Section A: Beginner-friendly Home Dashboard."""
    metrics = bundle["metrics"]

    st.markdown(
        """
        <div class="hero-card">
            <h1>AI-Based Student Performance Prediction System</h1>
            <p>
                Enter a student's daily study hours, attendance, and previous exam marks
                to get an easy-to-understand performance estimate and practical study guidance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle.get("is_synthetic_data", False):
        st.warning(
            "**Demo Data Notice:** This app currently runs on **synthetic practice data** "
            "(`students.csv`) for learning and demonstration. Treat all numbers as an "
            "educational example, not real-world student predictions."
        )

    # 3-step quick start guide
    st.subheader("How to Use This App (3 Simple Steps)")
    step1, step2, step3 = st.columns(3)
    with step1:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">STEP 1</div>
                <div class="step-title">Enter Student Details</div>
                <p class="step-desc">Go to <strong>Predict Performance</strong> and adjust the 3 sliders (or click a sample profile).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with step2:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">STEP 2</div>
                <div class="step-title">Read the Result &amp; Tips</div>
                <p class="step-desc">See whether the student is <strong>Needs Support</strong>, <strong>On Track</strong>, or <strong>Strong Performance</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with step3:
        st.markdown(
            """
            <div class="step-card">
                <div class="step-num">STEP 3</div>
                <div class="step-title">Explore Charts &amp; History</div>
                <p class="step-desc">View class patterns in <strong>Data Visualizations</strong> and review saved records in <strong>Prediction History</strong>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    st.button(
        "Start a Prediction Now →",
        type="primary",
        on_click=navigate_to,
        args=("Predict Performance",),
    )

    st.divider()

    # Friendly explanation of the 3 output categories
    st.subheader("What the 3 Result Categories Mean")
    cat_cols = st.columns(3)
    for col, label in zip(cat_cols, CLASS_LABELS):
        accent = CATEGORY_COLORS[label]
        bg = CATEGORY_BG[label]
        badge = CATEGORY_BADGE[label]
        desc = CATEGORY_DESCRIPTIONS[label]
        with col:
            st.markdown(
                f"""
                <div class="category-info-card" style="background-color:{bg}; border-color:{accent};">
                    <div class="category-info-title" style="color:{accent};">{html.escape(label)}</div>
                    <div style="font-size:0.78rem; font-weight:600; color:#475569; margin-bottom:0.35rem;">{html.escape(badge)}</div>
                    <p class="category-info-text">{html.escape(desc)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # Plain-English KPI row
    st.subheader("Model Snapshot (Demo Test Results)")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        kpi_card("Demo Students", str(metrics["total_rows"]), "Total records loaded")
    with col2:
        kpi_card("Accuracy", f"{metrics['accuracy'] * 100:.1f}%", "Overall correct rate")
    with col3:
        kpi_card("Precision", f"{metrics['precision_weighted'] * 100:.1f}%", "Correct when predicted")
    with col4:
        kpi_card("Recall", f"{metrics['recall_weighted'] * 100:.1f}%", "Found actual cases")
    with col5:
        kpi_card("F1-Score", f"{metrics['f1_weighted'] * 100:.1f}%", "Overall balance score")

    with st.expander("What do these metrics mean? (Simple Guide)"):
        st.markdown(
            f"""
            - **Accuracy ({metrics['accuracy'] * 100:.1f}%):** Out of **{metrics['test_size']}** unseen test students, the model predicted the right category this percentage of the time.
            - **Precision ({metrics['precision_weighted'] * 100:.1f}%):** When the model assigns a category, how often that assignment is right.
            - **Recall ({metrics['recall_weighted'] * 100:.1f}%):** Out of all students who truly belong to a category, how many the model successfully spotted.
            - **F1-Score ({metrics['f1_weighted'] * 100:.1f}%):** A single score that balances Precision and Recall together.
            - **Train / Test Split:** The model learned from **{metrics['train_size']}** students and was tested on **{metrics['test_size']}** separate students it had never seen before (prevents cheating / data leakage).
            """
        )

    st.markdown("")

    left_col, right_col = st.columns([1.15, 1])
    with left_col:
        st.subheader("Which Factor Matters Most?")
        st.caption("How strongly each input helps the Random Forest decide the category.")
        imp_dict = metrics.get("feature_importances", {})
        if imp_dict:
            imp_df = pd.DataFrame(
                {
                    "Feature": [FEATURE_LABELS.get(k, k) for k in imp_dict.keys()],
                    "Importance (%)": [round(v * 100, 1) for v in imp_dict.values()],
                }
            ).sort_values("Importance (%)", ascending=True)

            fig_imp = px.bar(
                imp_df,
                x="Importance (%)",
                y="Feature",
                orientation="h",
                text="Importance (%)",
                color="Importance (%)",
                color_continuous_scale=["#93C5FD", "#1E40AF"],
            )
            fig_imp.update_layout(
                height=265,
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=10, r=25, t=15, b=10),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            fig_imp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(fig_imp, width="stretch")

    with right_col:
        st.subheader("About the Saved Model")
        calibrated_text = "Yes (5-fold sigmoid)" if bundle.get("confidence_calibrated") else "No — hidden in predictions"
        st.markdown(
            f"""
            <div class="section-card">
                <p><strong>Algorithm:</strong> Random Forest Classifier</p>
                <p><strong>Inputs Used:</strong> Study Hours, Attendance %, Previous Marks</p>
                <p><strong>Last Trained:</strong> {html.escape(bundle.get('trained_at', 'N/A'))}</p>
                <p style="margin-bottom:0;"><strong>Confidence Shown?</strong> {html.escape(calibrated_text)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Technical Model Details (For Viva / Examiners)"):
            st.markdown(
                f"""
                - **Model type:** `{bundle.get('model_name', 'Random Forest Classifier')}`
                - **Data split:** Stratified 80/20 (`{metrics['train_size']}` train / `{metrics['test_size']}` test) performed before training and calibration
                - **Brier Score (raw / calibrated):** `{metrics.get('brier_score_raw', 0):.4f}` / `{metrics.get('brier_score_calibrated', 0):.4f}`
                - **Log Loss:** `{metrics.get('log_loss', 0):.4f}`
                """
            )

    with st.expander("Preview Sample Dataset (First 10 Anonymized Rows)"):
        preview_cols = [c for c in ["student_id", *FEATURE_COLUMNS, TARGET_COLUMN] if c in df.columns]
        friendly_preview = df[preview_cols].head(10).rename(
            columns={
                "student_id": "Student ID",
                "study_hours": "Study Hours / Day",
                "attendance_percentage": "Attendance (%)",
                "previous_marks": "Previous Marks (%)",
                "performance_category": "Performance Category",
            }
        )
        st.dataframe(friendly_preview, hide_index=True, width="stretch")


def render_prediction_page(df: pd.DataFrame, bundle: dict) -> None:
    """Sections B & C: Clear, guided Student Input Form and Prediction Result."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>Predict Student Performance</h1>
            <p>Fill in the student's details below (or click a sample button) to get an instant prediction and study tips.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle.get("is_synthetic_data", False):
        st.info(
            "**Educational Demo:** Results are based on synthetic practice data and are meant for learning and guidance only."
        )

    # Ensure widget session keys exist before rendering
    if "input_name" not in st.session_state:
        st.session_state["input_name"] = ""
    if "input_hours" not in st.session_state:
        st.session_state["input_hours"] = 4.0
    if "input_attendance" not in st.session_state:
        st.session_state["input_attendance"] = 75
    if "input_marks" not in st.session_state:
        st.session_state["input_marks"] = 70

    def load_sample(profile_key: str) -> None:
        profile = SAMPLE_PROFILES[profile_key]
        st.session_state["input_name"] = profile["name"]
        st.session_state["input_hours"] = profile["study_hours"]
        st.session_state["input_attendance"] = profile["attendance"]
        st.session_state["input_marks"] = profile["marks"]

    # Quick-fill sample buttons for effortless demos
    st.markdown("**Try a quick example (optional):**")
    s1, s2, s3, _ = st.columns([1.2, 1.2, 1.2, 2.4])
    with s1:
        st.button("Low Profile", on_click=load_sample, args=("low",), width="stretch")
    with s2:
        st.button("Average Profile", on_click=load_sample, args=("avg",), width="stretch")
    with s3:
        st.button("High Profile", on_click=load_sample, args=("high",), width="stretch")

    st.markdown("")

    avg_hours = float(df["study_hours"].mean())
    avg_att = float(df["attendance_percentage"].mean())
    avg_marks = float(df["previous_marks"].mean())

    with st.form("prediction_form"):
        student_name = st.text_input(
            "1. Student Name",
            key="input_name",
            placeholder="e.g., Aarav Sharma",
            max_chars=60,
            help="Stored with the student's academic details and prediction in the Supabase database.",
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            study_hours = st.slider(
                "2. Study Hours Per Day",
                min_value=0.0,
                max_value=24.0,
                step=0.5,
                key="input_hours",
                help="Average self-study time per day outside classes.",
            )
            st.caption(f"Demo dataset average: **{avg_hours:.1f} hrs/day**")
        with col2:
            attendance_percentage = st.slider(
                "3. Attendance Percentage (%)",
                min_value=0,
                max_value=100,
                step=1,
                key="input_attendance",
                help="Percentage of scheduled classes attended.",
            )
            st.caption(f"Demo dataset average: **{avg_att:.1f}%**")
        with col3:
            previous_marks = st.slider(
                "4. Previous Examination Marks (%)",
                min_value=0,
                max_value=100,
                step=1,
                key="input_marks",
                help="Percentage marks scored in the most recent exam.",
            )
            st.caption(f"Demo dataset average: **{avg_marks:.1f}%**")

        st.markdown("")
        submitted = st.form_submit_button("Predict Performance", type="primary")

    if submitted:
        is_valid, errors, cleaned = validate_student_input(
            student_name=student_name,
            study_hours=study_hours,
            attendance_percentage=attendance_percentage,
            previous_marks=previous_marks,
        )

        if not is_valid:
            for msg in errors:
                st.error(msg)
            return

        # Build a DataFrame with exact training column names to avoid feature warnings
        input_df = pd.DataFrame(
            [
                {
                    "study_hours": cleaned["study_hours"],
                    "attendance_percentage": cleaned["attendance_percentage"],
                    "previous_marks": cleaned["previous_marks"],
                }
            ]
        )[bundle["feature_columns"]]

        try:
            model = bundle["model"]
            predicted_label = str(model.predict(input_df)[0])
            confidence_calibrated = bool(bundle.get("confidence_calibrated", False))
            probabilities = None
            confidence_pct = None

            if confidence_calibrated and hasattr(model, "predict_proba"):
                raw_probs = model.predict_proba(input_df)[0]
                model_classes = list(model.classes_)
                probabilities = {
                    label: float(raw_probs[model_classes.index(label)])
                    for label in bundle["class_labels"]
                }
                confidence_pct = round(probabilities[predicted_label] * 100, 1)
        except Exception as exc:
            st.error(f"Prediction failed due to an unexpected model error: {exc}")
            return

        # Save all submitted student data and prediction result to Supabase backend
        saved_ok, saved_row, save_err = save_student_prediction(
            student_name=cleaned["student_name"],
            study_hours=cleaned["study_hours"],
            attendance_percentage=cleaned["attendance_percentage"],
            previous_marks=cleaned["previous_marks"],
            predicted_category=predicted_label,
            confidence_pct=confidence_pct,
            probabilities=probabilities,
            model_name=str(bundle.get("model_name", "Random Forest Classifier")),
            is_synthetic_data=bool(bundle.get("is_synthetic_data", False)),
        )

        # Also keep a copy in session state as an immediate fallback
        if "prediction_history" not in st.session_state:
            st.session_state["prediction_history"] = []

        record = {
            "Timestamp": (
                str(saved_row.get("created_at", ""))[:19].replace("T", " ")
                if saved_row and saved_row.get("created_at")
                else datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ),
            "Student Name": cleaned["student_name"],
            "Study Hours": cleaned["study_hours"],
            "Attendance (%)": cleaned["attendance_percentage"],
            "Previous Marks (%)": cleaned["previous_marks"],
            "Predicted Category": predicted_label,
        }
        if confidence_pct is not None:
            record["Calibrated Confidence (%)"] = confidence_pct

        st.session_state["prediction_history"].insert(0, record)

        accent = CATEGORY_COLORS.get(predicted_label, "#2563EB")
        bg = CATEGORY_BG.get(predicted_label, "#EFF6FF")
        badge = CATEGORY_BADGE.get(predicted_label, "")
        safe_name = html.escape(cleaned["student_name"])
        safe_label = html.escape(predicted_label)
        safe_badge = html.escape(badge)
        safe_desc = html.escape(CATEGORY_DESCRIPTIONS.get(predicted_label, ""))

        if saved_ok:
            st.success("Done! Student data and prediction saved to Supabase.")
        else:
            st.warning(
                f"Prediction completed, but saving to Supabase failed: {save_err} "
                "The result is still kept in this browser session."
            )
        st.markdown(
            f"""
            <div class="result-card" style="background-color:{bg}; border-color:{accent};">
                <div class="result-pill" style="background-color:{accent};">{safe_badge}</div>
                <div style="font-size:0.86rem; color:#475569; font-weight:600;">
                    ESTIMATED RESULT FOR {safe_name.upper()}
                </div>
                <div class="result-category" style="color:{accent};">
                    {safe_label}
                </div>
                <p style="margin:0; color:#1E293B; font-size:0.98rem;">{safe_desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Entered values vs averages in plain sight
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric(
                "Study Hours / Day",
                f"{cleaned['study_hours']:g} hrs",
                f"{cleaned['study_hours'] - avg_hours:+.1f} hrs vs avg",
            )
        with m2:
            st.metric(
                "Attendance",
                f"{cleaned['attendance_percentage']:g}%",
                f"{cleaned['attendance_percentage'] - avg_att:+.1f}% vs avg",
            )
        with m3:
            st.metric(
                "Previous Marks",
                f"{cleaned['previous_marks']:g}%",
                f"{cleaned['previous_marks'] - avg_marks:+.1f}% vs avg",
            )

        # Show confidence ONLY when properly calibrated
        if confidence_calibrated and probabilities is not None:
            st.subheader(f"Calibrated Prediction Confidence: {confidence_pct:.1f}%")
            prob_df = pd.DataFrame(
                {
                    "Category": list(probabilities.keys()),
                    "Probability (%)": [round(v * 100, 1) for v in probabilities.values()],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Category",
                y="Probability (%)",
                color="Category",
                color_discrete_map=CATEGORY_COLORS,
                text="Probability (%)",
            )
            fig_prob.update_layout(
                height=260,
                showlegend=False,
                yaxis=dict(range=[0, 105]),
                margin=dict(l=10, r=10, t=15, b=10),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            fig_prob.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(fig_prob, width="stretch")
        else:
            st.info(
                "**Note:** Only the predicted category is shown here (no % confidence) "
                "to avoid showing misleading probability numbers."
            )
            with st.expander("Technical reason (why confidence % is hidden)"):
                st.write(
                    "Post-hoc sigmoid calibration did not improve the multiclass Brier score "
                    f"over the raw Random Forest probabilities ({bundle['metrics']['brier_score_raw']:.4f} "
                    f"raw vs. {bundle['metrics']['brier_score_calibrated']:.4f} calibrated)."
                )

        left_chart, right_tips = st.columns([1.05, 1])
        with left_chart:
            st.subheader("How This Student Compares")
            st.plotly_chart(build_comparison_chart(df, cleaned), width="stretch")
        with right_tips:
            st.subheader("Helpful Next Steps")
            for tip in STUDY_TIPS.get(predicted_label, []):
                st.markdown(f"- {tip}")
            with st.expander("See detailed number breakdown"):
                for line in build_feature_explanation(df, cleaned, predicted_label):
                    st.markdown(f"- {line}")

        st.warning(
            "**Reminder:** This prediction is **educational guidance only**, "
            "not a definitive assessment of a student's ability or future results."
        )


def render_visualizations_page(df: pd.DataFrame, bundle: dict) -> None:
    """Section D: Charts with plain-English reading hints."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>Data Visualizations &amp; Model Evaluation</h1>
            <p>See how study hours, attendance, and marks relate to performance — and check how well the model performed on test data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bundle.get("is_synthetic_data", False):
        st.warning("These charts visualize the **synthetic demo dataset** (`students.csv`).")

    # Interactive Plotly distribution charts with short takeaways
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        fig_att = px.histogram(
            df,
            x="attendance_percentage",
            color=TARGET_COLUMN,
            color_discrete_map=CATEGORY_COLORS,
            category_orders={TARGET_COLUMN: CLASS_LABELS},
            nbins=20,
            barmode="overlay",
            opacity=0.72,
            title="Attendance Percentage Distribution",
            labels={
                "attendance_percentage": "Attendance (%)",
                TARGET_COLUMN: "Category",
            },
        )
        fig_att.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=340)
        st.plotly_chart(fig_att, width="stretch")
        st.caption("Students with higher attendance appear more often in **Strong Performance** (green).")

    with row1_col2:
        fig_hours = px.histogram(
            df,
            x="study_hours",
            color=TARGET_COLUMN,
            color_discrete_map=CATEGORY_COLORS,
            category_orders={TARGET_COLUMN: CLASS_LABELS},
            nbins=18,
            barmode="overlay",
            opacity=0.72,
            title="Study Hours Per Day Distribution",
            labels={
                "study_hours": "Study Hours / Day",
                TARGET_COLUMN: "Category",
            },
        )
        fig_hours.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=340)
        st.plotly_chart(fig_hours, width="stretch")
        st.caption("More daily study hours generally shift profiles from red toward blue and green.")

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        fig_marks = px.histogram(
            df,
            x="previous_marks",
            color=TARGET_COLUMN,
            color_discrete_map=CATEGORY_COLORS,
            category_orders={TARGET_COLUMN: CLASS_LABELS},
            nbins=20,
            barmode="overlay",
            opacity=0.72,
            title="Previous Examination Marks Distribution",
            labels={
                "previous_marks": "Previous Marks (%)",
                TARGET_COLUMN: "Category",
            },
        )
        fig_marks.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=340)
        st.plotly_chart(fig_marks, width="stretch")
        st.caption("Previous marks are the strongest single clue, though overlap occurs near boundaries.")

    with row2_col2:
        counts_df = (
            df[TARGET_COLUMN]
            .value_counts()
            .reindex(CLASS_LABELS, fill_value=0)
            .reset_index()
        )
        counts_df.columns = ["Performance Category", "Number of Students"]
        fig_cat = px.bar(
            counts_df,
            x="Performance Category",
            y="Number of Students",
            color="Performance Category",
            color_discrete_map=CATEGORY_COLORS,
            text="Number of Students",
            title="How Many Students Are in Each Category?",
        )
        fig_cat.update_layout(
            showlegend=False,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            height=340,
        )
        fig_cat.update_traces(textposition="outside")
        st.plotly_chart(fig_cat, width="stretch")
        st.caption("All 3 categories are balanced so the model learns each group fairly.")

    st.divider()
    st.subheader("How Often Was the Model Right? (Confusion Matrix)")

    cm_array = np.array(bundle["metrics"]["confusion_matrix"])
    correct_count = int(np.trace(cm_array))
    total_test = int(np.sum(cm_array))
    missed_count = total_test - correct_count

    cm_col, report_col = st.columns([1.05, 1])
    with cm_col:
        fig_cm = create_confusion_matrix_figure(cm_array, bundle["class_labels"])
        st.pyplot(fig_cm, width="stretch")
        plt.close(fig_cm)

    with report_col:
        st.markdown(
            f"""
            <div class="section-card">
                <p style="margin-bottom:0.4rem;"><strong>Quick Summary ({total_test} unseen test students):</strong></p>
                <p style="margin-bottom:0.25rem;">✅ <strong>{correct_count}</strong> predicted correctly (dark blue diagonal boxes).</p>
                <p style="margin-bottom:0;">🔄 <strong>{missed_count}</strong> placed in a different category (off-diagonal boxes).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        report_dict = bundle["metrics"].get("classification_report", {})
        rows = []
        for label in bundle["class_labels"]:
            entry = report_dict.get(label, {})
            rows.append(
                {
                    "Category": label,
                    "Precision": f"{entry.get('precision', 0) * 100:.1f}%",
                    "Recall": f"{entry.get('recall', 0) * 100:.1f}%",
                    "F1-Score": f"{entry.get('f1-score', 0) * 100:.1f}%",
                    "Students Tested": int(entry.get("support", 0)),
                }
            )
        st.markdown("**Score Breakdown by Category**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Hover over any bar chart above to inspect exact counts and ranges.")


def _format_supabase_records(rows: list[dict]) -> pd.DataFrame:
    """Convert raw Supabase rows into a clean display DataFrame."""
    formatted = []
    for row in rows:
        created_raw = str(row.get("created_at") or "")
        timestamp_str = created_raw[:19].replace("T", " ") + " UTC" if created_raw else ""
        item = {
            "Timestamp": timestamp_str,
            "Student Name": row.get("student_name", ""),
            "Study Hours": row.get("study_hours"),
            "Attendance (%)": row.get("attendance_percentage"),
            "Previous Marks (%)": row.get("previous_marks"),
            "Predicted Category": row.get("predicted_category", ""),
        }
        if row.get("confidence_pct") is not None:
            item["Calibrated Confidence (%)"] = row.get("confidence_pct")
        if row.get("model_name"):
            item["Model"] = row.get("model_name")
        formatted.append(item)
    return pd.DataFrame(formatted)


def render_history_page() -> None:
    """Section E: Persistent Supabase prediction history with summary cards and CSV export."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>Prediction History</h1>
            <p>Review every student record saved to your Supabase backend and export the table as a CSV file anytime.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    loaded_ok, db_rows, load_err = fetch_student_predictions(limit=500)
    if loaded_ok:
        st.success(
            "**Connected to Supabase:** Every submitted student record is stored persistently "
            "in the `student_predictions` table."
        )
        history_df = _format_supabase_records(db_rows) if db_rows else pd.DataFrame()
        source_label = "Stored in Supabase"
    else:
        st.warning(
            f"**Could not load records from Supabase:** {load_err} "
            "Showing current browser session records instead."
        )
        session_history = st.session_state.get("prediction_history", [])
        history_df = pd.DataFrame(session_history) if session_history else pd.DataFrame()
        source_label = "This session (fallback)"

    if history_df.empty:
        st.markdown(
            """
            <div class="section-card">
                <h4 style="margin-top:0; color:#1E3A8A;">No student predictions saved yet</h4>
                <p style="margin-bottom:0; color:#475569;">
                    Submit a student's details in <strong>Predict Performance</strong> — every record will be saved to Supabase and appear right here.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Go to Predict Performance →",
            type="primary",
            on_click=navigate_to,
            args=("Predict Performance",),
        )
        return

    # Quick at-a-glance counts
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Records", str(len(history_df)), source_label)
    with c2:
        kpi_card("Needs Support", str(int((history_df["Predicted Category"] == "Needs Support").sum())), "Flagged for help")
    with c3:
        kpi_card("On Track", str(int((history_df["Predicted Category"] == "On Track").sum())), "Steady progress")
    with c4:
        kpi_card("Strong Perf.", str(int((history_df["Predicted Category"] == "Strong Performance").sum())), "Doing very well")

    st.dataframe(history_df, hide_index=True, width="stretch")

    col1, col2, _ = st.columns([1.2, 1.4, 3.4])
    with col1:
        csv_bytes = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download as CSV",
            data=csv_bytes,
            file_name="student_prediction_history.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with col2:
        if st.button("Refresh from Supabase", width="stretch"):
            st.rerun()


def main() -> None:
    """Application entry point."""
    st.set_page_config(
        page_title="AI Student Performance Predictor",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_theme()

    # Load dataset and trained model with clear error messages if missing or corrupted
    try:
        df, _ = load_clean_data(str(DATASET_PATH))
    except Exception as exc:
        st.error(f"**Dataset Error:** {exc}")
        st.stop()

    try:
        bundle = load_model_bundle(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"**Model Error:** {exc}")
        st.stop()

    # Ensure page state exists so Home / History buttons can navigate smoothly
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = NAV_OPTIONS[0]

    # Sidebar navigation
    st.sidebar.markdown("## 🎓 Student AI Predictor")
    st.sidebar.caption("Easy Academic Performance Guide")
    st.sidebar.divider()

    page = st.sidebar.radio(
        "Go to Page",
        options=NAV_OPTIONS,
        key="nav_page",
    )

    st.sidebar.markdown(
        """
        <div class="sidebar-tip">
            <strong>Quick Tip:</strong><br>
            New here? Open <strong>Predict Performance</strong> and click a sample profile button to test it in 1 click.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.divider()
    backend_status = "Supabase Connected" if is_supabase_configured() else "Not Configured"
    st.sidebar.caption(
        f"Demo records: **{len(df)}**\n\n"
        f"Data mode: **{'Synthetic Demo' if bundle.get('is_synthetic_data') else 'Custom / Public'}**\n\n"
        f"Backend: **{backend_status}**\n\n"
        "Guidance only — not a definitive academic assessment."
    )

    if page == "Home Dashboard":
        render_home_page(df, bundle)
    elif page == "Predict Performance":
        render_prediction_page(df, bundle)
    elif page == "Data Visualizations":
        render_visualizations_page(df, bundle)
    elif page == "Prediction History":
        render_history_page()


if __name__ == "__main__":
    main()
