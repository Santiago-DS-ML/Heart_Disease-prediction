# ❤️ Heart Disease AI — Cardiovascular Risk Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange?logo=xgboost)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red?logo=streamlit)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20Heart%20Disease-lightgrey)

An end-to-end machine learning project for cardiovascular risk detection, from data exploration to a deployed clinical decision-support web app.

---

## 🧠 Project Overview

This project uses the **UCI Heart Disease dataset** to train a binary classifier that predicts the presence or absence of heart disease in a patient, based on clinical features. The final model is served through an interactive **Streamlit** web application.

---

## 📁 Project Structure

```
heart-disease-ai/
├── HD.ipynb             # Full ML pipeline notebook
├── app.py               # Streamlit web application
├── xgb_model.pkl        # Saved XGBoost model
├── train.csv            # Dataset
├── coeur3.png           # App icon
└── README.md
```

---

## 📊 Dataset

- **Source:** UCI Heart Disease Dataset
- **Target variable:** `Heart Disease` → encoded as `HD` (0 = Absence, 1 = Presence)
- **Features used after selection:**

| Feature | Description |
|---|---|
| Age | Patient age |
| Sex | 0 = Female, 1 = Male |
| Chest Pain Type | Typical / Atypical / Non-anginal / Asymptomatic |
| Max HR | Maximum heart rate achieved |
| Exercise Induced Angina | Yes / No |
| ST Depression | ST segment depression induced by exercise |
| Slope of ST | Slope of the peak exercise ST segment |
| Number of Vessels Fluro | Number of major vessels (0–3) colored by fluoroscopy |
| Thallium | Thallium stress test result |

> **Variables removed:** Blood Pressure, Cholesterol, FBS over 120, EKG results — dropped after correlation analysis showed low predictive contribution.

---

## 🔍 Exploratory Data Analysis

- Correlation bar chart (features vs. target)
- Full correlation heatmap across all numeric variables
- Patient health distribution histogram

---

## 🤖 Models Trained & Compared

| Model | Notes |
|---|---|
| Logistic Regression | Baseline with StandardScaler pipeline |
| Random Forest | 200 estimators, max depth 5 |
| K-Nearest Neighbors | k=5 |
| Linear SVC | C=1.0 |
| **XGBoost** ✅ | **300 estimators, max depth 8, lr=0.1 — best performer** |

All models were evaluated with **classification report**, **confusion matrix**, and **ROC-AUC score**.

---

## 📈 Final Model Performance (XGBoost)

- **Cross-validation:** 5-fold Stratified K-Fold
- **Metric:** ROC-AUC
- **ROC Curve** plotted with AUC score

### 🔑 Most Important Features (Permutation Importance)

1. **Thallium** — highest individual contribution
2. **Max HR** — strong negative correlation with disease
3. **Chest Pain Type** — key clinical indicator
4. **Number of Vessels Fluro** — critical imaging feature

> Other features, while individually weaker, contribute collectively to model performance.

---

## 🖥️ Streamlit App

An interactive web interface allowing clinical risk assessment in real time.

**Features:**
- Patient input form (sliders + dropdowns)
- Instant probability prediction
- Clear High Risk ⚠️ / Low Risk ✅ output
- Live scrolling ECG animation (LEAD II style)
- Clean hospital-grade UI

**Run locally:**

```bash
pip install streamlit xgboost scikit-learn joblib pandas
streamlit run app.py
```

---

## 🛠️ Tech Stack

- `pandas`, `numpy` — data manipulation
- `matplotlib`, `seaborn` — visualizations
- `scikit-learn` — preprocessing, modeling, evaluation
- `xgboost` — final model
- `joblib` — model serialization
- `streamlit` — web application

---

## ⚠️ Disclaimer

This tool is a **portfolio project** and an **AI clinical decision-support prototype**. It is not intended for real medical diagnosis. Always consult a qualified healthcare professional.
