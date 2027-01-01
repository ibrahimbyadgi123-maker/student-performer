# AI-Based Student Performance Prediction System

An interactive, beginner-friendly **Machine Learning web application** built with Python, Scikit-learn, and Streamlit. It analyzes a student's daily study hours, attendance percentage, and previous examination marks to predict an academic performance category:

- **Needs Support**
- **On Track**
- **Strong Performance**

> **Important Educational Notice:** The included `students.csv` file is **synthetic demonstration data** created for learning and project presentation. Evaluation metrics shown in this README and dashboard illustrate the machine learning workflow and must **not** be presented as real-world predictive accuracy. Predictions are intended as **educational guidance only**, not a definitive assessment.

---

## Suggested GitHub Repository Name

`ai-student-performance-predictor`

---

## Dashboard Overview

![Model Evaluation Overview](assets/dashboard.png)

*(Tip: After running `streamlit run app.py`, you can also replace `assets/dashboard.png` with a screenshot of your live browser dashboard.)*

---

## Key Features

- **Home Dashboard:** Project summary, anonymized student record count, test-set evaluation KPIs (Accuracy, Precision, Recall, F1-Score), feature importance chart, calibration status, and sample dataset preview.
- **Interactive Prediction Form:** Student name input and validated sliders for Study Hours (0–24), Attendance Percentage (0–100%), and Previous Marks (0–100%).
- **Responsible Confidence Display:** Prediction confidence percentages are displayed **only** if post-hoc probability calibration improves the multiclass Brier score over raw Random Forest probabilities.
- **Contextual Explanations & Study Tips:** Compares entered values against dataset averages and suggests practical next steps.
- **Data Visualizations:** Interactive Plotly histograms/bar charts for attendance, study hours, previous marks, and category counts, plus a Matplotlib confusion matrix heatmap and per-class metrics table.
- **Session-Only History & Privacy:** Stores submitted predictions only in browser memory (`st.session_state`), provides CSV export and a **Clear History** button, and does not save personal names permanently to disk.
- **Beginner-Friendly Error Handling:** Handles missing datasets, missing/corrupted models, missing/invalid inputs, and unexpected prediction errors with clear messages.

---

## Technologies Used

- **Language:** Python 3.13
- **Web Dashboard:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (`RandomForestClassifier`, `CalibratedClassifierCV`)
- **Visualization:** Plotly (interactive charts), Matplotlib (confusion matrix)
- **Model Persistence:** Joblib
- **Dataset Format:** CSV (`students.csv`)

---

## Project Folder Structure

```text
Student_Performance_Predictor/
│
├── app.py                   # Streamlit web dashboard (UI, charts, predictions, history)
├── train_model.py           # Trains, evaluates, and saves the ML model bundle
├── students.csv             # Synthetic demo student dataset (450 anonymized rows)
├── model.pkl                # Saved Random Forest model and evaluation metrics
├── requirements.txt         # Required Python packages
├── README.md                # Project documentation
│
├── utils/
│   └── preprocessing.py     # Dataset loader, cleaner, input validator, demo data generator
│
└── assets/
    └── dashboard.png        # Overview visualization image for GitHub
```

---

## Current Demo Model Metrics (Synthetic Data)

From the latest run of `python train_model.py` on the **450-row synthetic demo dataset** (360 train / 90 held-out test, stratified 80/20 split performed before training):

| Metric | Value |
|---|---|
| Model Selected | Random Forest Classifier |
| Accuracy | 72.22% |
| Precision (weighted) | 72.67% |
| Recall (weighted) | 72.22% |
| F1-Score (weighted) | 72.41% |
| Brier Score (raw / calibrated) | 0.4065 / 0.4087 |
| Log Loss | 0.7092 |
| Confidence Shown? | No (calibration did not improve Brier score) |

**Feature Importances:** Previous Marks `38.9%` · Attendance `31.8%` · Study Hours `29.3%`

---

## Installation and Execution (Windows & VS Code)

### 1. Install Python
Install Python 3.12 or 3.13 from [python.org](https://www.python.org/downloads/) and check **"Add Python to PATH"** during setup. Verify in VS Code terminal:
```powershell
python --version
```

### 2. Open the Project Folder
```powershell
cd "c:\Users\Dell\ibrahim project\Student_Performance_Predictor"
```

### 3. Create & Activate a Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.)*

### 4. Install Required Libraries
```powershell
python -m pip install -r requirements.txt
```

### 5. Prepare the Dataset (Demo CSV)
```powershell
python utils/preprocessing.py
```
This creates `students.csv` (clearly labeled `synthetic_demo`). You can also replace `students.csv` with a public dataset that contains the columns `study_hours`, `attendance_percentage`, `previous_marks`, and `performance_category`.

### 6. Train the Machine Learning Model
```powershell
python train_model.py
```
This trains the Random Forest model without data leakage, evaluates it on the unseen test set, and saves `model.pkl`.

### 7. Run the Streamlit Dashboard
```powershell
streamlit run app.py
```
Open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## Testing Checklist

1. **Low attendance & low marks:** e.g., `1.0` study hrs, `45%` attendance, `35%` marks → predicts **Needs Support**.
2. **Average attendance & average marks:** e.g., `4.5` study hrs, `75%` attendance, `68%` marks → predicts **On Track**.
3. **High attendance & high marks:** e.g., `8.5` study hrs, `95%` attendance, `92%` marks → predicts **Strong Performance**.
4. **Invalid inputs:** marks `> 100`, attendance `< 0`, study hours `> 24`, or non-numeric strings → blocked by `validate_student_input()` with clear error messages.
5. **Missing inputs:** blank student name or `None` values → blocked before calling the model.
6. **Missing files:** temporarily renaming `students.csv` or `model.pkl` triggers a friendly error banner instead of crashing.

---

## Future Improvements

- Train and benchmark on a verified, real-world public educational dataset (with proper ethical review).
- Compare Random Forest against Logistic Regression, Gradient Boosting, and Decision Trees using cross-validation.
- Add more relevant academic features (assignment completion rate, quiz scores, class participation).
- Export individual printable PDF guidance reports for academic mentors.
- Add automated `pytest` unit tests and GitHub Actions CI.

---

## Resume Description (Ready to Copy)

**AI-Based Student Performance Prediction System | Python, Scikit-learn, Streamlit, Plotly, Pandas**
- Developed an interactive Streamlit web dashboard using a Random Forest Classifier to categorize student performance (*Needs Support*, *On Track*, *Strong Performance*) from study hours, attendance, and prior exam marks.
- Implemented leakage-free preprocessing, stratified 80/20 train/test splitting, probability calibration checking (Brier score), confusion matrix visualization, and Joblib model persistence.
- Added input validation, session-only privacy-preserving history with CSV export, and clear error handling for missing datasets, invalid inputs, and model errors.
