"""
utils/preprocessing.py
----------------------
Helper functions for loading, cleaning, validating, and preparing
student academic data for the Student Performance Prediction System.

NOTE: The default generated dataset (students.csv) is SYNTHETIC data
created for educational demonstration only. Do not treat metrics on
synthetic data as real-world predictive accuracy.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Exact column names used across the whole project (single source of truth)
FEATURE_COLUMNS = [
    "study_hours",
    "attendance_percentage",
    "previous_marks",
]
TARGET_COLUMN = "performance_category"

# Ordered list of performance labels (lowest to highest)
CLASS_LABELS = [
    "Needs Support",
    "On Track",
    "Strong Performance",
]

# Allowed realistic input ranges
VALID_RANGES = {
    "study_hours": (0.0, 24.0),
    "attendance_percentage": (0.0, 100.0),
    "previous_marks": (0.0, 100.0),
}


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the student dataset from a CSV file with beginner-friendly errors."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {path}. "
            "Run 'python utils/preprocessing.py' to create the demo students.csv file."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"The dataset file '{path}' is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read CSV file '{path}': {exc}") from exc

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Expected at least: {required_columns}"
        )

    return df


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean raw dataset rows WITHOUT fitting any statistical transformers
    (such as averages or scalers) across the whole dataset.
    This helps prevent data leakage before train/test splitting.
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    # Convert numeric feature columns; bad strings become NaN
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Drop rows with missing target labels BEFORE converting labels to strings
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(str).str.strip()

    # Drop rows with missing feature values
    before_missing = len(cleaned)
    cleaned = cleaned.dropna(subset=FEATURE_COLUMNS)
    dropped_missing = initial_rows - len(cleaned)

    # Keep only rows with recognized performance categories
    before_labels = len(cleaned)
    cleaned = cleaned[cleaned[TARGET_COLUMN].isin(CLASS_LABELS)]
    dropped_invalid_labels = before_labels - len(cleaned)

    # Keep only rows whose values are inside valid numeric ranges
    before_ranges = len(cleaned)
    for col, (low, high) in VALID_RANGES.items():
        cleaned = cleaned[(cleaned[col] >= low) & (cleaned[col] <= high)]
    dropped_out_of_range = before_ranges - len(cleaned)

    # Remove exact duplicate records
    before_dupes = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    dropped_duplicates = before_dupes - len(cleaned)

    # Reset row index cleanly (0, 1, 2, ...)
    cleaned = cleaned.reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No valid rows remained after cleaning the dataset.")

    report = {
        "initial_rows": initial_rows,
        "dropped_missing_or_non_numeric": dropped_missing,
        "dropped_invalid_labels": dropped_invalid_labels,
        "dropped_out_of_range": dropped_out_of_range,
        "dropped_duplicates": dropped_duplicates,
        "final_rows": len(cleaned),
    }
    return cleaned, report


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) from the target label (y)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def _parse_float(value, field_label: str, low: float, high: float) -> tuple[float | None, str | None]:
    """Safely convert a single input value to float and check its allowed range."""
    if value is None or isinstance(value, bool):
        return None, f"{field_label} is missing or invalid."

    if isinstance(value, str) and value.strip() == "":
        return None, f"{field_label} cannot be empty."

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, f"{field_label} must be a valid number."

    if not np.isfinite(number):
        return None, f"{field_label} must be a finite number."

    if number < low or number > high:
        return None, f"{field_label} must be between {low:g} and {high:g}."

    return round(number, 2), None


def validate_student_input(
    student_name,
    study_hours,
    attendance_percentage,
    previous_marks,
) -> tuple[bool, list[str], dict | None]:
    """
    Validate all user inputs before running a prediction.

    Returns:
        (is_valid, error_messages, cleaned_values)
    """
    errors: list[str] = []

    # Validate student name
    if student_name is None or not isinstance(student_name, str) or student_name.strip() == "":
        errors.append("Student Name is required and cannot be empty.")
        clean_name = ""
    else:
        clean_name = " ".join(student_name.strip().split())
        if len(clean_name) > 60:
            errors.append("Student Name must be 60 characters or fewer.")

    # Validate numeric academic inputs
    hours, err_hours = _parse_float(study_hours, "Study Hours Per Day", *VALID_RANGES["study_hours"])
    if err_hours:
        errors.append(err_hours)

    attendance, err_att = _parse_float(
        attendance_percentage,
        "Attendance Percentage",
        *VALID_RANGES["attendance_percentage"],
    )
    if err_att:
        errors.append(err_att)

    marks, err_marks = _parse_float(
        previous_marks,
        "Previous Examination Marks",
        *VALID_RANGES["previous_marks"],
    )
    if err_marks:
        errors.append(err_marks)

    if errors:
        return False, errors, None

    cleaned_values = {
        "student_name": clean_name,
        "study_hours": hours,
        "attendance_percentage": attendance,
        "previous_marks": marks,
    }
    return True, [], cleaned_values


def create_synthetic_dataset(
    csv_path: str | Path,
    n_samples: int = 450,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate a clearly labeled SYNTHETIC demonstration dataset (students.csv).

    We add realistic random noise so the categories overlap slightly near the
    boundaries, mimicking real-world factors (exam anxiety, health, prior basics)
    that are not captured by only 3 input features.
    """
    rng = np.random.default_rng(random_state)

    # Create varied student study habits, attendance, and prior exam marks
    study_hours = np.round(np.clip(rng.normal(loc=4.5, scale=2.2, size=n_samples), 0.5, 11.0), 1)
    attendance = np.round(
        np.clip(58.0 + 4.2 * study_hours + rng.normal(loc=0.0, scale=11.0, size=n_samples), 35.0, 100.0),
        1,
    )
    previous_marks = np.round(
        np.clip(
            18.0 + 0.52 * attendance + 3.0 * study_hours + rng.normal(loc=0.0, scale=10.5, size=n_samples),
            22.0,
            99.0,
        ),
        1,
    )

    # Weighted score + realistic unobserved noise (e.g., exam stress, sleep, topic difficulty)
    normalized_hours = (study_hours / 10.0) * 100.0
    latent_score = (
        0.50 * previous_marks
        + 0.30 * attendance
        + 0.20 * normalized_hours
        + rng.normal(loc=0.0, scale=7.5, size=n_samples)
    )

    # Split into three balanced categories using quantiles so each class is well represented
    low_cut, high_cut = np.quantile(latent_score, [0.33, 0.67])
    categories = np.where(
        latent_score < low_cut,
        "Needs Support",
        np.where(latent_score < high_cut, "On Track", "Strong Performance"),
    )

    df = pd.DataFrame(
        {
            "student_id": [f"S{idx:03d}" for idx in range(1, n_samples + 1)],
            "study_hours": study_hours,
            "attendance_percentage": attendance,
            "previous_marks": previous_marks,
            "performance_category": categories,
            "data_source": "synthetic_demo",
        }
    )

    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    output_csv = project_root / "students.csv"
    generated_df = create_synthetic_dataset(output_csv)
    raw_df = load_dataset(output_csv)
    cleaned_df, clean_report = clean_dataset(raw_df)

    print(f"Created synthetic demo dataset at: {output_csv}")
    print("Cleaning report:", clean_report)
    print("\nCategory counts:")
    print(cleaned_df[TARGET_COLUMN].value_counts().reindex(CLASS_LABELS))
    print("\nFirst 5 rows:")
    print(cleaned_df.head())
