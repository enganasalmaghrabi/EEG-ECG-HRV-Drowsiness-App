
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score
)

import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="EEG-ECG HRV Drowsiness App",
    layout="wide"
)

st.title("EEG–ECG HRV Drowsiness Risk Assessment App")
st.caption("Rule-based physiological assessment + exploratory machine learning using EEG, ECG, and HRV biomarkers.")

st.warning(
    "Educational and research prototype only. Not clinically approved and not a replacement for professional medical judgment."
)

HR_THR = -10
ALPHA_THR = 50
BETA_THR = -30

tab1, tab2, tab3, tab4 = st.tabs([
    "Manual Risk Calculator",
    "HRV + ML Dashboard",
    "Subject Explorer",
    "Dataset Viewer"
])

# ==============================
# TAB 1
# ==============================
with tab1:
    st.header("Manual Drowsiness Risk Calculator")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Heart Rate")
        baseline_hr = st.number_input("Baseline HR (bpm)", min_value=20.0, max_value=200.0, value=72.0)
        current_hr = st.number_input("Current HR (bpm)", min_value=20.0, max_value=200.0, value=65.0)

    with c2:
        st.subheader("Alpha Power")
        baseline_alpha = st.number_input("Baseline Alpha Power", min_value=0.000001, value=1.0, format="%.6f")
        current_alpha = st.number_input("Current Alpha Power", min_value=0.000001, value=1.7, format="%.6f")

    with c3:
        st.subheader("Beta Power")
        baseline_beta = st.number_input("Baseline Beta Power", min_value=0.000001, value=1.0, format="%.6f")
        current_beta = st.number_input("Current Beta Power", min_value=0.000001, value=0.6, format="%.6f")

    if st.button("Check Drowsiness Risk", type="primary"):
        delta_hr = ((current_hr - baseline_hr) / baseline_hr) * 100
        delta_alpha = ((current_alpha - baseline_alpha) / baseline_alpha) * 100
        delta_beta = ((current_beta - baseline_beta) / baseline_beta) * 100

        hr_condition = delta_hr < HR_THR
        alpha_condition = delta_alpha > ALPHA_THR
        beta_condition = delta_beta < BETA_THR
        score = int(hr_condition) + int(alpha_condition) + int(beta_condition)

        gfig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": "Drowsiness Score"},
            gauge={
                "axis": {"range": [0, 3]},
                "bar": {"color": "red" if score >= 2 else "orange" if score == 1 else "green"},
                "steps": [
                    {"range": [0, 1], "color": "#DFF5E1"},
                    {"range": [1, 2], "color": "#FFF2CC"},
                    {"range": [2, 3], "color": "#F8D7DA"},
                ],
            }
        ))
        st.plotly_chart(gfig, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("HR Change", f"{delta_hr:.2f}%")
        m2.metric("Alpha Change", f"{delta_alpha:.2f}%")
        m3.metric("Beta Change", f"{delta_beta:.2f}%")

        if score >= 2:
            st.error("High Drowsiness Risk | Alarm ACTIVE")
        elif score == 1:
            st.warning("Moderate Risk | Continue Monitoring")
        else:
            st.success("Low Risk / Normal | Alarm NOT ACTIVE")

        result_table = pd.DataFrame({
            "Biomarker": ["Heart Rate", "Alpha Power", "Beta Power"],
            "Change (%)": [delta_hr, delta_alpha, delta_beta],
            "Rule": ["Delta HR < -10%", "Delta Alpha > +50%", "Delta Beta < -30%"],
            "Condition Met": [hr_condition, alpha_condition, beta_condition]
        })

        st.dataframe(result_table, use_container_width=True)

        fig = px.bar(
            result_table,
            x="Biomarker",
            y="Change (%)",
            text="Change (%)",
            title="Physiological Percentage Change"
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

# ==============================
# Helpers
# ==============================
def prepare_data(df):
    df.columns = df.columns.str.strip()

    required_cols = [
        "Subject",
        "Baseline_HR",
        "Mean_HR",
        "SDNN_ms",
        "RMSSD_ms",
        "Mean_Alpha_Change",
        "Mean_Beta_Change",
        "Num_Alarms"
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return None, missing

    df = df.copy()
    df = df.dropna(subset=[
        "Mean_HR",
        "SDNN_ms",
        "RMSSD_ms",
        "Mean_Alpha_Change",
        "Mean_Beta_Change",
        "Num_Alarms"
    ])

    threshold = df["Num_Alarms"].median()
    df["Risk_Label"] = (df["Num_Alarms"] >= threshold).astype(int)
    df["Risk_Class"] = df["Risk_Label"].map({0: "Low Risk", 1: "High Risk"})

    return df, []

def get_uploaded_dataframe(uploader_key):
    uploaded = st.file_uploader(
        "Upload All_Subjects_Results_With_HRV.xlsx",
        type=["xlsx"],
        key=uploader_key
    )
    if uploaded is None:
        return None
    return pd.read_excel(uploaded)

# ==============================
# TAB 2
# ==============================
with tab2:
    st.header("HRV + Machine Learning Dashboard")

    df_raw = get_uploaded_dataframe("ml_file")

    if df_raw is None:
        st.info("Upload the Excel file containing SDNN_ms and RMSSD_ms.")
    else:
        df, missing = prepare_data(df_raw)

        if missing:
            st.error(f"Missing required columns: {missing}")
            st.stop()

        threshold = df["Num_Alarms"].median()
        features = ["Mean_HR", "SDNN_ms", "RMSSD_ms", "Mean_Alpha_Change", "Mean_Beta_Change"]
        X = df[features]
        y = df["Risk_Label"]

        if len(np.unique(y)) < 2:
            st.error("The generated labels contain only one class.")
            st.stop()

        st.subheader("Dataset Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Subjects", len(df))
        c2.metric("Median Alarm Threshold", f"{threshold:.0f}")
        c3.metric("Low Risk", int((df["Risk_Label"] == 0).sum()))
        c4.metric("High Risk", int((df["Risk_Label"] == 1).sum()))

        st.caption("Label definition: High Risk = Num_Alarms greater than or equal to the median alarm count.")

        test_size = st.slider("Test Size", 0.2, 0.5, 0.3, 0.05)
        random_state = st.number_input("Random State", value=42, step=1)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state), stratify=y
        )

        models = {
            "SVM": Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel="rbf", probability=True))]),
            "KNN": Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=3))]),
            "Decision Tree": DecisionTreeClassifier(random_state=int(random_state)),
            "Random Forest": RandomForestClassifier(n_estimators=200, random_state=int(random_state))
        }

        results = []
        predictions = {}
        probabilities = {}

        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            predictions[name] = pred

            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(X_test)[:, 1]
            else:
                prob = pred
            probabilities[name] = prob

            results.append({
                "Model": name,
                "Accuracy (%)": accuracy_score(y_test, pred) * 100,
                "Precision (%)": precision_score(y_test, pred, zero_division=0) * 100,
                "Recall (%)": recall_score(y_test, pred, zero_division=0) * 100,
                "F1-score (%)": f1_score(y_test, pred, zero_division=0) * 100,
            })

        results_df = pd.DataFrame(results)

        st.subheader("Model Performance Metrics")
        st.dataframe(results_df, use_container_width=True)

        fig_metrics = px.bar(
            results_df.melt(id_vars="Model", var_name="Metric", value_name="Value"),
            x="Model",
            y="Value",
            color="Metric",
            barmode="group",
            title="Machine Learning Model Performance"
        )
        fig_metrics.update_layout(yaxis_title="Score (%)")
        st.plotly_chart(fig_metrics, use_container_width=True)

        best_model_name = results_df.sort_values("Accuracy (%)", ascending=False).iloc[0]["Model"]
        st.success(f"Best model by accuracy: {best_model_name}")

        st.subheader("Cross-Validation Accuracy")
        cv_results = []
        min_class_count = int(np.min(np.bincount(y)))
        n_splits = max(2, min(5, min_class_count))

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(random_state))

        for name, model in models.items():
            scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
            cv_results.append({
                "Model": name,
                "CV Mean Accuracy (%)": scores.mean() * 100,
                "CV Std (%)": scores.std() * 100
            })

        cv_df = pd.DataFrame(cv_results)
        st.dataframe(cv_df, use_container_width=True)

        fig_cv = px.bar(cv_df, x="Model", y="CV Mean Accuracy (%)", error_y="CV Std (%)",
                        title="Cross-Validation Accuracy")
        fig_cv.update_layout(yaxis_range=[0, 100])
        st.plotly_chart(fig_cv, use_container_width=True)

        st.subheader("ROC Curve and AUC")
        roc_fig = go.Figure()

        auc_table = []

        for name in models.keys():
            fpr, tpr, _ = roc_curve(y_test, probabilities[name])
            roc_auc = auc(fpr, tpr)
            auc_table.append({"Model": name, "AUC": roc_auc})
            roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} AUC={roc_auc:.2f}"))

        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash")))
        roc_fig.update_layout(
            title="ROC Curve",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            width=800,
            height=500
        )
        st.plotly_chart(roc_fig, use_container_width=True)
        st.dataframe(pd.DataFrame(auc_table), use_container_width=True)

        st.subheader("Confusion Matrix")
        selected_model = st.selectbox("Select model", list(models.keys()))
        cm = confusion_matrix(y_test, predictions[selected_model])
        cm_df = pd.DataFrame(cm, index=["Actual Low", "Actual High"], columns=["Predicted Low", "Predicted High"])

        fig_cm = px.imshow(
            cm_df,
            text_auto=True,
            title=f"Confusion Matrix - {selected_model}",
            color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader("Feature Importance")
        rf = RandomForestClassifier(n_estimators=200, random_state=int(random_state))
        rf.fit(X_train, y_train)

        importance_df = pd.DataFrame({
            "Feature": features,
            "Importance": rf.feature_importances_
        }).sort_values("Importance", ascending=False)

        st.dataframe(importance_df, use_container_width=True)

        fig_imp = px.bar(
            importance_df,
            x="Feature",
            y="Importance",
            title="Random Forest Feature Importance",
            text="Importance"
        )
        fig_imp.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig_imp, use_container_width=True)

        st.subheader("Download ML Outputs")

        labeled_csv = df.to_csv(index=False).encode("utf-8")
        ml_csv = results_df.to_csv(index=False).encode("utf-8")
        importance_csv = importance_df.to_csv(index=False).encode("utf-8")

        d1, d2, d3 = st.columns(3)
        d1.download_button("Download Labeled Dataset CSV", labeled_csv, "Final_HRV_ML_Dataset.csv", "text/csv")
        d2.download_button("Download Model Results CSV", ml_csv, "ML_Results_HRV.csv", "text/csv")
        d3.download_button("Download Feature Importance CSV", importance_csv, "Feature_Importance_HRV.csv", "text/csv")

# ==============================
# TAB 3
# ==============================
with tab3:
    st.header("Subject Explorer")

    df_raw_subj = get_uploaded_dataframe("subject_file")

    if df_raw_subj is None:
        st.info("Upload the same HRV Excel file to explore subject-level risk.")
    else:
        df, missing = prepare_data(df_raw_subj)

        if missing:
            st.error(f"Missing required columns: {missing}")
            st.stop()

        selected_subject = st.selectbox("Select Subject", df["Subject"].tolist())
        row = df[df["Subject"] == selected_subject].iloc[0]

        score_value = 1 if row["Risk_Class"] == "High Risk" else 0

        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=score_value,
            title={"text": f"Subject {int(selected_subject)} Risk Class"},
            gauge={
                "axis": {"range": [0, 1]},
                "bar": {"color": "red" if score_value == 1 else "green"},
                "steps": [
                    {"range": [0, 0.5], "color": "#DFF5E1"},
                    {"range": [0.5, 1], "color": "#F8D7DA"},
                ],
            }
        ))
        st.plotly_chart(gauge, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Num Alarms", int(row["Num_Alarms"]))
        c2.metric("SDNN", f"{row['SDNN_ms']:.2f} ms")
        c3.metric("RMSSD", f"{row['RMSSD_ms']:.2f} ms")
        c4.metric("Risk Class", row["Risk_Class"])

        feature_row = row[[
            "Mean_HR",
            "SDNN_ms",
            "RMSSD_ms",
            "Mean_Alpha_Change",
            "Mean_Beta_Change",
            "Num_Alarms",
            "Risk_Class"
        ]].to_frame().T

        st.dataframe(feature_row, use_container_width=True)

        radar_features = ["Mean_HR", "SDNN_ms", "RMSSD_ms", "Mean_Alpha_Change", "Mean_Beta_Change"]
        normalized = []
        for f in radar_features:
            min_v = df[f].min()
            max_v = df[f].max()
            val = row[f]
            if max_v == min_v:
                normalized.append(0)
            else:
                normalized.append((val - min_v) / (max_v - min_v))

        radar_fig = go.Figure()
        radar_fig.add_trace(go.Scatterpolar(
            r=normalized,
            theta=radar_features,
            fill="toself",
            name=f"Subject {int(selected_subject)}"
        ))
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title="Subject Normalized Feature Profile"
        )
        st.plotly_chart(radar_fig, use_container_width=True)

# ==============================
# TAB 4
# ==============================
with tab4:
    st.header("Dataset Viewer")

    uploaded2 = st.file_uploader("Upload the HRV Excel file for viewing", type=["xlsx"], key="viewer_file")

    if uploaded2 is not None:
        viewer_df = pd.read_excel(uploaded2)
        st.dataframe(viewer_df, use_container_width=True)

        st.subheader("Basic Statistics")
        st.dataframe(viewer_df.describe(), use_container_width=True)

        numeric_cols = viewer_df.select_dtypes(include=np.number).columns.tolist()
        if len(numeric_cols) >= 2:
            st.subheader("Correlation Heatmap")
            corr = viewer_df[numeric_cols].corr()
            corr_fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Feature Correlation Matrix")
            st.plotly_chart(corr_fig, use_container_width=True)
    else:
        st.info("Upload an Excel file to view the dataset.")
