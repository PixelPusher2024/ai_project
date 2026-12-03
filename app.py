from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

ROOT = Path(__file__).parent
M = ROOT / "models"

@st.cache_resource
def load_all():
    return {
        "knn":        joblib.load(M / "knn_model.pkl"),
        "dt":         joblib.load(M / "dt_model.pkl"),
        "mlp":        joblib.load(M / "mlp_model.pkl"),
        "km":         joblib.load(M / "kmeans_model.pkl"),
        "seg_scaler": joblib.load(M / "seg_scaler.pkl"),
        "prep_full":  joblib.load(M / "preprocessor.pkl"),         # DT + MLP
        "prep_no_seg":joblib.load(M / "preprocessor_no_seg.pkl"),  # For live KNN and explainability
        "snap":       joblib.load(M / "data_snapshot.pkl"),
    }

art = load_all()
X_train = art["snap"]["X_train"]; y_train = art["snap"]["y_train"]
X_test  = art["snap"]["X_test"];  y_test  = art["snap"]["y_test"]

@st.cache_resource
def build_live_preprocessed():
    Xtr_full = art["prep_no_seg"].transform(X_train)
    Xte_full = art["prep_no_seg"].transform(X_test)
    return Xtr_full, Xte_full

Xtr_noseg, Xte_noseg = build_live_preprocessed()

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")
st.title("📞 Telecom Customer Churn Prediction")

if "k_value" not in st.session_state:
    st.session_state["k_value"] = 13

tab1, tab2 = st.tabs(["🔍 Predict a customer", "📊 Tune k & compare models"])

# ================== TAB 1: Prediction ==================
with tab1:
    with st.sidebar:
        st.header("Customer Profile")
        tenure  = st.slider("Tenure (months)", 0, 72, 12)
        monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 70.0)
        total   = st.number_input("Total Charges ($)", 0.0, 9000.0, 1000.0)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        payment  = st.selectbox("Payment Method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])

    input_full = pd.DataFrame([{
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": tenure, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": internet, "OnlineSecurity": online_security,
        "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": tech_support,
        "StreamingTV": "No", "StreamingMovies": "No", "Contract": contract,
        "PaperlessBilling": "Yes", "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total, "Segment": 0,
    }])

    show_knn = st.checkbox("Show KNN Nearest Neighbors (Explainability)")
    
    if st.button("Predict churn risk", type="primary"):
        st.session_state["predict_clicked"] = True
        st.session_state["input_full"] = input_full
        st.session_state["tenure"] = tenure
        st.session_state["monthly"] = monthly
        st.session_state["total"] = total

    if st.session_state.get("predict_clicked", False):
        input_full = st.session_state["input_full"]
        tenure = st.session_state["tenure"]
        monthly = st.session_state["monthly"]
        total = st.session_state["total"]

        seg = int(art["km"].predict(art["seg_scaler"].transform([[tenure, monthly, total]]))[0])
        input_full.loc[0, "Segment"] = seg

        # DT and MLP were trained WITH Segment
        p_dt  = art["dt"].predict_proba(input_full)[0][1]
        p_mlp = art["mlp"].predict_proba(input_full)[0][1]
        
        # FIX: The saved KNN model (pipeline) still expects the 'Segment' column because of how it was trained. 
        # So we pass input_full to it to avoid the ValueError.
        p_knn = art["knn"].predict_proba(input_full)[0][1]

        rec_label = "Churn" if p_dt >= 0.5 else "No Churn"
        st.metric("🎯 Recommended model (Decision Tree) — Churn probability",
                  f"{p_dt:.1%}", rec_label)

        c1, c2 = st.columns(2)
        c1.metric("KNN (comparison)",    f"{p_knn:.1%}", "Churn" if p_knn >= 0.5 else "No Churn")
        c2.metric("MLP (comparison)",    f"{p_mlp:.1%}", "Churn" if p_mlp >= 0.5 else "No Churn")

        labels = {0: "High-value, loyal", 1: "Low-value, at-risk", 2: "Medium-value"}
        st.info(f"**K-Means Segment:** {labels.get(seg, seg)} (cluster {seg})")

        (st.error if p_dt >= 0.5 else st.success)(
            f"{'⚠️ High' if p_dt >= 0.5 else '✅ Low'} churn risk — Decision Tree probability {p_dt:.1%}"
        )

        # --- Explainable AI: Dynamic KNN ---
        if show_knn:
            dynamic_k = st.session_state["k_value"]
            
            # FIX: For explainability, we use the no-seg preprocessor on both query and train data
            X_query = art["prep_no_seg"].transform(input_full)
            
            nn = NearestNeighbors(n_neighbors=dynamic_k).fit(Xtr_noseg)
            distances, indices = nn.kneighbors(X_query)
            
            neighbor_labels = y_train.iloc[indices[0]]
            churn_count = neighbor_labels.sum()
            
            st.warning(f"**KNN Logic (k={dynamic_k}):** Out of the {dynamic_k} most similar historical customers, **{churn_count} churned**.")

# ================== TAB 2: Live k + comparison ==================
with tab2:
    st.subheader("Live KNN tuning")
    st.caption("Move the slider to see how the metrics change for different k values.")

    k = st.slider("Number of neighbours (k)", 1, 25, st.session_state["k_value"], step=2)
    st.session_state["k_value"] = k
    
    knn_live = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(Xtr_noseg, y_train)
    pred  = knn_live.predict(Xte_noseg)
    proba = knn_live.predict_proba(Xte_noseg)[:, 1]

    acc = accuracy_score(y_test, pred)
    prec = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, proba)
    
    st.write(f"### Currently testing: k = {k}")
    
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy",  f"{acc*100:.2f}%")
    c2.metric("Precision", f"{prec*100:.2f}%")
    c3.metric("Recall",    f"{rec*100:.2f}%")
    c4.metric("F1",        f"{f1*100:.2f}%")
    c5.metric("ROC-AUC",   f"{auc*100:.2f}%")

    chart_data = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        "Score": [acc, prec, rec, f1, auc]
    }).set_index("Metric")
    st.bar_chart(chart_data)

    st.write(f"**Live Neighbor Test (k={k}):**")
    nn_live = NearestNeighbors(n_neighbors=k).fit(Xtr_noseg)
    dist, idx = nn_live.kneighbors(Xte_noseg[:1])
    live_churn_count = y_train.iloc[idx[0]].sum()
    st.info(f"Looking at the first test customer, for **k={k}**, the model finds **{live_churn_count} churners** among their {k} nearest neighbors.")

    st.write("**Confusion matrix (live KNN):**")
    cm = confusion_matrix(y_test, pred)
    st.dataframe(pd.DataFrame(cm, index=["Actual No Churn", "Actual Churn"],
                              columns=["Pred No Churn", "Pred Churn"]))

    st.divider()
    st.subheader("Fixed Trained Models Comparison (Threshold 0.5)")
    st.dataframe(pd.DataFrame([
        {"Model": "KNN (trained)",               "Accuracy": 0.7665, "Precision": 0.5620, "Recall": 0.5455, "F1": 0.5536, "ROC-AUC": 0.7976},
        {"Model": "Decision Tree (Recommended)", "Accuracy": 0.7523, "Precision": 0.5222, "Recall": 0.7861, "F1": 0.6275, "ROC-AUC": 0.8359},
        {"Model": "MLP Neural Network",          "Accuracy": 0.7984, "Precision": 0.6679, "Recall": 0.4786, "F1": 0.5576, "ROC-AUC": 0.8391},
    ]), hide_index=True)