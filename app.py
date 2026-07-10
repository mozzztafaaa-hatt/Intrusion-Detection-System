
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Cybersecurity IDS", layout="wide")

TOP_FEATURES = [
    'src_bytes','dst_bytes','flag_SF','dst_host_same_srv_rate',
    'dst_host_srv_count','logged_in','same_srv_rate',
    'dst_host_srv_serror_rate','diff_srv_rate',
    'protocol_type_icmp','dst_host_same_src_port_rate',
    'dst_host_diff_srv_rate','count','flag_S0','service_http'
]

st.title("🛡️ Cybersecurity IDS")

st.sidebar.header("⚙️ Model Configuration")
selected_model_name = st.sidebar.selectbox(
    "Choose ML Model for Prediction:",
    ["Random Forest", "XGBoost"]
)

@st.cache_resource
def load_selected_model(model_name):
    if model_name == "Random Forest":
        return joblib.load('random_forest_model.pkl')
    return joblib.load('xgboost_model.pkl')

model = load_selected_model(selected_model_name)

tab1, tab2 = st.tabs(["Single Prediction", "CSV Prediction"])

with tab1:

    c1, c2, c3 = st.columns(3)

    with c1:
        src_bytes = st.number_input("src_bytes", 0, value=100)
        dst_bytes = st.number_input("dst_bytes", 0, value=100)
        count = st.number_input("count", 0, value=1)
        dst_host_srv_count = st.number_input("dst_host_srv_count", 0, value=1)

    with c2:
        protocol_type = st.selectbox("protocol_type", ["tcp","udp","icmp"])
        service = st.selectbox("service", ["http","other"])
        flag = st.selectbox("flag", ["SF","S0","other"])
        logged_in = st.selectbox("logged_in",[0,1])

    with c3:
        dst_host_same_srv_rate = st.slider("dst_host_same_srv_rate",0.0,1.0,0.0)
        same_srv_rate = st.slider("same_srv_rate",0.0,1.0,0.0)
        dst_host_srv_serror_rate = st.slider("dst_host_srv_serror_rate",0.0,1.0,0.0)
        diff_srv_rate = st.slider("diff_srv_rate",0.0,1.0,0.0)
        dst_host_same_src_port_rate = st.slider("dst_host_same_src_port_rate",0.0,1.0,0.0)
        dst_host_diff_srv_rate = st.slider("dst_host_diff_srv_rate",0.0,1.0,0.0)

    if st.button("Predict"):
        full_input = pd.DataFrame([{
            'src_bytes': src_bytes,
            'dst_bytes': dst_bytes,
            'flag_SF': 1 if flag == "SF" else 0,
            'dst_host_same_srv_rate': dst_host_same_srv_rate,
            'dst_host_srv_count': dst_host_srv_count,
            'logged_in': logged_in,
            'same_srv_rate': same_srv_rate,
            'dst_host_srv_serror_rate': dst_host_srv_serror_rate,
            'diff_srv_rate': diff_srv_rate,
            'protocol_type_icmp': 1 if protocol_type == "icmp" else 0,
            'dst_host_same_src_port_rate': dst_host_same_src_port_rate,
            'dst_host_diff_srv_rate': dst_host_diff_srv_rate,
            'count': count,
            'flag_S0': 1 if flag == "S0" else 0,
            'service_http': 1 if service == "http" else 0
        }])

        full_input = full_input[TOP_FEATURES]

        prediction = model.predict(full_input)[0]

        if hasattr(model, "predict_proba"):
            probability = np.max(model.predict_proba(full_input)[0]) * 100
            st.write(f"Confidence: {probability:.2f}%")

        st.success(f"Prediction: {prediction}")

with tab2:
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

        processed = pd.get_dummies(data)

        for col in TOP_FEATURES:
            if col not in processed.columns:
                processed[col] = 0

        processed = processed[TOP_FEATURES]

        preds = model.predict(processed)

        data["Prediction"] = preds
        st.dataframe(data)
