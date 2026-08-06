# AI-Powered Multi-Disease Prediction System

An explainable ML web app that predicts risk for **Diabetes, Heart Disease, Liver Disease,
and Chronic Kidney Disease**, with SHAP-based explanations for every prediction.

Built as a major project for the InternElite AI/ML Internship.

---

## Features

- 4 trained ML models (Random Forest) on real clinical datasets
- SHAP explainability — shows *why* each prediction was made, not just the score
- Risk-level color coding (Low / Moderate / High)
- Combined health report across all 4 tests → downloadable PDF
- Mock doctor appointment booking with specialist auto-recommendation
- Purple-themed UI throughout

## Datasets Used

| Disease | Source | Records |
|---|---|---|
| Diabetes | Pima Indians Diabetes Dataset | 768 |
| Heart Disease | UCI Cleveland Heart Disease Dataset | 303 |
| Liver Disease | Indian Liver Patient Dataset (ILPD) | 583 |
| Kidney Disease | UCI Chronic Kidney Disease Dataset | 400 |

## Model Performance

| Disease | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Diabetes | 76.6% | 0.679 | 0.825 |
| Heart Disease | 82.0% | 0.853 | 0.910 |
| Liver Disease | 76.1% | 0.835 | 0.822 |
| Kidney Disease | 100.0%* | 1.000 | 1.000 |

*\*Kidney's 100% accuracy reflects a known characteristic of this small, cleanly-separated
public dataset (400 rows) — not a claim of clinical perfection. Worth mentioning proactively
in your viva as evidence you understand the limitation, not something to hide.*

---

## Project Structure

```
multi-disease-prediction/
├── app/
│   └── streamlit_app.py       # Main Streamlit application (all UI + prediction logic)
├── data/
│   ├── diabetes.csv
│   ├── heart.csv
│   ├── liver.csv
│   └── kidney.csv
├── models/
│   ├── diabetes_model.pkl     # Bundled: model + imputer + scaler + SHAP explainer
│   ├── heart_model.pkl
│   ├── liver_model.pkl
│   ├── kidney_model.pkl
│   └── training_results.json  # Saved metrics from training run
├── reports/                   # Generated PDF reports land here at runtime
├── train_models.py            # Run this to retrain all 4 models from scratch
├── report_generator.py        # PDF health report generator (reportlab)
├── requirements.txt
└── README.md
```

---

## How to Run Locally (Windows Command Prompt)

1. **Navigate into the project folder:**
   ```
   cd multi-disease-prediction
   ```

2. **Create and activate a virtual environment** (only the first time):
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
   *(On future runs, just activate — don't recreate the venv.)*

3. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain models from scratch:**
   ```
   python train_models.py
   ```
   This isn't required — trained models are already included in `models/`.

5. **Run the app:**
   ```
   streamlit run app/streamlit_app.py
   ```

6. Open the URL shown in the terminal (usually `http://localhost:8501`) in your browser.

---

## Deploying to Streamlit Community Cloud

1. Push this folder to a new GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click **New app**, select your repo, and set the main file path to:
   ```
   app/streamlit_app.py
   ```
4. Deploy. Streamlit Cloud will auto-install from `requirements.txt`.

---

## Disclaimer

This is an **academic screening tool**, not a certified diagnostic device. Predictions are
based on statistical patterns in public datasets and should never replace professional
medical evaluation.
