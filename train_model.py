"""
train_model.py
--------------
Trains, calibrates, evaluates, and saves the Random Forest Classifier
for the AI-Based Student Performance Prediction System.

Run this file from the project root folder:
    python train_model.py
"""

from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from utils.preprocessing import (
    CLASS_LABELS,
    FEATURE_COLUMNS,
    clean_dataset,
    load_dataset,
    split_features_and_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "students.csv"
MODEL_PATH = PROJECT_ROOT / "model.pkl"


def multiclass_brier_score(y_true, y_proba, class_labels) -> float:
    """
    Compute the average multiclass Brier score (lower is better calibrated).
    Measures how close predicted probabilities are to the actual 0/1 outcomes.
    """
    label_to_index = {label: idx for idx, label in enumerate(class_labels)}
    one_hot = np.zeros((len(y_true), len(class_labels)), dtype=float)
    for row_idx, label in enumerate(y_true):
        one_hot[row_idx, label_to_index[label]] = 1.0
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def train_and_save_model(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
) -> dict:
    """Load data, prevent leakage, train + calibrate Random Forest, evaluate, and save."""
    # Step 1: Load raw dataset
    raw_df = load_dataset(dataset_path)

    # Detect whether this dataset is labeled as synthetic demo data
    is_synthetic = False
    if "data_source" in raw_df.columns:
        is_synthetic = bool(
            raw_df["data_source"].astype(str).str.lower().str.contains("synthetic").any()
        )

    # Step 2: Clean invalid/missing/duplicate rows (NO statistical fitting yet)
    df, cleaning_report = clean_dataset(raw_df)

    # Step 3: Separate input features (X) and target label (y)
    X, y = split_features_and_target(df)

    # Step 4: Split into training (80%) and testing (20%) sets FIRST to prevent leakage
    # stratify=y keeps the same category proportions in both train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Step 5: Define the base Random Forest model (beginner-friendly, balanced settings)
    base_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42,
    )

    # Step 6: Check raw Random Forest calibration on test set (fit ONLY on X_train)
    raw_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=4,
        random_state=42,
    )
    raw_rf.fit(X_train, y_train)
    raw_proba = raw_rf.predict_proba(X_test)
    # Reorder columns to match CLASS_LABELS order
    raw_order = [list(raw_rf.classes_).index(label) for label in CLASS_LABELS]
    raw_proba_ordered = raw_proba[:, raw_order]
    brier_raw = multiclass_brier_score(y_test, raw_proba_ordered, CLASS_LABELS)

    # Step 7: Train sigmoid-calibrated Random Forest using 5-fold CV INSIDE X_train only
    # This tries to improve probability calibration with zero test-set leakage
    calibrated_model = CalibratedClassifierCV(
        estimator=base_rf,
        method="sigmoid",
        cv=5,
    )
    calibrated_model.fit(X_train, y_train)

    cal_proba = calibrated_model.predict_proba(X_test)
    cal_order = [list(calibrated_model.classes_).index(label) for label in CLASS_LABELS]
    cal_proba_ordered = cal_proba[:, cal_order]
    brier_calibrated = multiclass_brier_score(y_test, cal_proba_ordered, CLASS_LABELS)

    # Step 8: Select the better-calibrated model honestly and evaluate ONLY the saved model
    confidence_is_calibrated = brier_calibrated <= brier_raw
    if confidence_is_calibrated:
        selected_model = calibrated_model
        selected_model_name = "Calibrated Random Forest Classifier (5-fold sigmoid)"
        y_proba_ordered = cal_proba_ordered
        mean_importances = np.mean(
            [
                cal_clf.estimator.feature_importances_
                for cal_clf in calibrated_model.calibrated_classifiers_
            ],
            axis=0,
        )
    else:
        selected_model = raw_rf
        selected_model_name = "Random Forest Classifier"
        y_proba_ordered = raw_proba_ordered
        mean_importances = raw_rf.feature_importances_

    y_pred = selected_model.predict(X_test)

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_weighted = float(
        precision_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    recall_weighted = float(
        recall_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_test, y_pred, average="weighted", zero_division=0)
    )
    precision_macro = float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    )
    recall_macro = float(
        recall_score(y_test, y_pred, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_test, y_pred, average="macro", zero_division=0)
    )
    test_log_loss = float(log_loss(y_test, y_proba_ordered, labels=CLASS_LABELS))

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )

    feature_importances = {
        feature: round(float(score), 4)
        for feature, score in zip(FEATURE_COLUMNS, mean_importances)
    }

    # Save everything needed by the Streamlit app into one Joblib bundle
    model_bundle = {
        "model": selected_model,
        "model_name": selected_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "class_labels": CLASS_LABELS,
        "is_synthetic_data": is_synthetic,
        "confidence_calibrated": confidence_is_calibrated,
        "cleaning_report": cleaning_report,
        "metrics": {
            "accuracy": round(accuracy, 4),
            "precision_weighted": round(precision_weighted, 4),
            "recall_weighted": round(recall_weighted, 4),
            "f1_weighted": round(f1_weighted, 4),
            "precision_macro": round(precision_macro, 4),
            "recall_macro": round(recall_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "brier_score_raw": round(brier_raw, 4),
            "brier_score_calibrated": round(brier_calibrated, 4),
            "log_loss": round(test_log_loss, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": report_dict,
            "feature_importances": feature_importances,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "total_rows": int(len(df)),
        },
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    joblib.dump(model_bundle, model_path)
    return model_bundle


if __name__ == "__main__":
    bundle = train_and_save_model()
    metrics = bundle["metrics"]

    print("=" * 58)
    print("Model Training Complete!")
    print("=" * 58)
    print(f"Model saved to      : {MODEL_PATH}")
    print(f"Model type          : {bundle['model_name']}")
    print(f"Synthetic demo data : {bundle['is_synthetic_data']}")
    print(f"Total records used  : {metrics['total_rows']} (Train: {metrics['train_size']}, Test: {metrics['test_size']})")
    print("-" * 58)
    print(f"Accuracy            : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (weighted): {metrics['precision_weighted'] * 100:.2f}%")
    print(f"Recall (weighted)   : {metrics['recall_weighted'] * 100:.2f}%")
    print(f"F1-Score (weighted) : {metrics['f1_weighted'] * 100:.2f}%")
    print(f"Brier Score (raw)   : {metrics['brier_score_raw']:.4f}")
    print(f"Brier Score (cal.)  : {metrics['brier_score_calibrated']:.4f}")
    print(f"Log Loss            : {metrics['log_loss']:.4f}")
    print(f"Calibrated?         : {bundle['confidence_calibrated']}")
    print("-" * 58)
    print("Feature Importances:")
    for feat, imp in metrics["feature_importances"].items():
        print(f"  - {feat:22s}: {imp * 100:.1f}%")
    print("-" * 58)
    print("Confusion Matrix (rows=Actual, cols=Predicted):")
    print(f"Labels order: {bundle['class_labels']}")
    print(np.array(metrics["confusion_matrix"]))
    print("-" * 58)
    if bundle["is_synthetic_data"]:
        print("NOTE: These metrics are on SYNTHETIC demo data for education only.")
        print("      Do NOT present them as real-world predictive performance.")
