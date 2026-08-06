"""
Multi-Disease Prediction System - Model Training Pipeline
Trains 4 separate models: Diabetes, Heart Disease, Liver Disease, Kidney Disease
Each model is saved with its preprocessing pipeline + SHAP explainer for the Streamlit app.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import shap
import warnings
warnings.filterwarnings("ignore")

os.makedirs("models", exist_ok=True)
RANDOM_STATE = 42

results_summary = {}


def train_and_save(name, X, y, feature_names, categorical_cols=None):
    print(f"\n{'='*60}\nTraining: {name}\n{'='*60}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Impute missing values (median for numeric)
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # Train Random Forest (good balance of accuracy + SHAP compatibility + speed)
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=RANDOM_STATE, class_weight="balanced"
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        auc = None

    print(f"Accuracy:  {acc:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"F1 Score:  {f1:.3f}")
    if auc:
        print(f"ROC-AUC:   {auc:.3f}")

    # SHAP explainer (TreeExplainer works natively + fast on RandomForest)
    explainer = shap.TreeExplainer(model)

    # Save everything needed for inference in the app
    bundle = {
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
        "explainer": explainer,
        "feature_names": feature_names,
    }
    joblib.dump(bundle, f"models/{name}_model.pkl")
    print(f"Saved -> models/{name}_model.pkl")

    results_summary[name] = {
        "accuracy": round(acc, 3),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1_score": round(f1, 3),
        "roc_auc": round(auc, 3) if auc else None,
        "n_samples": len(X),
        "n_features": len(feature_names),
    }


# ---------------------------------------------------------------------------
# 1. DIABETES
# ---------------------------------------------------------------------------
df = pd.read_csv("data/diabetes.csv")
feature_cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                 "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
# 0 values in these clinical columns are actually missing data, not real zeros
for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
    df[col] = df[col].replace(0, np.nan)
X = df[feature_cols]
y = df["Outcome"]
train_and_save("diabetes", X, y, feature_cols)

# ---------------------------------------------------------------------------
# 2. HEART DISEASE
# ---------------------------------------------------------------------------
df = pd.read_csv("data/heart.csv", encoding="utf-8-sig")
df.columns = [c.strip() for c in df.columns]
feature_cols = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                 "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
X = df[feature_cols]
y = df["target"]
train_and_save("heart", X, y, feature_cols)

# ---------------------------------------------------------------------------
# 3. LIVER DISEASE
# ---------------------------------------------------------------------------
df = pd.read_csv("data/liver.csv")
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})
# Dataset column: 1 = liver disease, 2 = no disease -> convert to 1/0
df["Dataset"] = df["Dataset"].map({1: 1, 2: 0})
feature_cols = ["Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
                 "Alkaline_Phosphotase", "Alamine_Aminotransferase",
                 "Aspartate_Aminotransferase", "Total_Protiens", "Albumin",
                 "Albumin_and_Globulin_Ratio"]
X = df[feature_cols]
y = df["Dataset"]
train_and_save("liver", X, y, feature_cols)

# ---------------------------------------------------------------------------
# 4. KIDNEY DISEASE
# ---------------------------------------------------------------------------
df = pd.read_csv("data/kidney.csv")
df = df.drop(columns=["id"])
df["classification"] = df["classification"].str.strip()
df["classification"] = df["classification"].map({"ckd": 1, "notckd": 0})

binary_yn_cols = ["rbc", "pc"]  # normal/abnormal
for col in binary_yn_cols:
    df[col] = df[col].astype(str).str.strip().map({"normal": 1, "abnormal": 0})

presence_cols = ["pcc", "ba"]  # present/notpresent
for col in presence_cols:
    df[col] = df[col].astype(str).str.strip().map({"present": 1, "notpresent": 0})

yesno_cols = ["htn", "dm", "cad", "pe", "ane"]
for col in yesno_cols:
    df[col] = df[col].astype(str).str.strip().map({"yes": 1, "no": 0})

df["appet"] = df["appet"].astype(str).str.strip().map({"good": 1, "poor": 0})

feature_cols = [c for c in df.columns if c != "classification"]
X = df[feature_cols]
y = df["classification"]
train_and_save("kidney", X, y, feature_cols)

# ---------------------------------------------------------------------------
# Save results summary for report generation later
# ---------------------------------------------------------------------------
with open("models/training_results.json", "w") as f:
    json.dump(results_summary, f, indent=2)

print(f"\n{'='*60}")
print("ALL MODELS TRAINED SUCCESSFULLY")
print(f"{'='*60}")
for name, metrics in results_summary.items():
    print(f"{name.upper():10s} | Acc: {metrics['accuracy']:.1%} | F1: {metrics['f1_score']:.3f} | AUC: {metrics['roc_auc']}")
