import streamlit as st
import requests
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

# configuración de la página
st.set_page_config(page_title="Breast Cancer Detection", layout="wide")

st.title("🧬 Breast Cancer Detection App")
st.write("Neural Network model trained with the Wisconsin Breast Cancer Dataset")

# cargar dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# -----------------------------
# Información del dataset
# -----------------------------

st.subheader("Dataset Information")

col1, col2, col3 = st.columns(3)

col1.metric("Number of Samples", df.shape[0])
col2.metric("Number of Features", df.shape[1])
col3.metric("Classes", "Benign / Malignant")

st.write("Preview of the dataset:")

st.dataframe(df.head())

# -----------------------------
# Sidebar con features
# -----------------------------

st.sidebar.header("Patient Features")

features = []

for feature in data.feature_names:

    value = st.sidebar.slider(
        feature,
        float(df[feature].min()),
        float(df[feature].max()),
        float(df[feature].mean())
    )

    features.append(value)

# -----------------------------
# Predicción
# -----------------------------

st.subheader("Prediction")

if st.button("Predict Cancer"):

    url = "http://127.0.0.1:8000/predict"

    try:

        response = requests.post(
            url,
            json={"features": features}
        )

        result = response.json()

        st.write("API Response:", result)

        if "prediction" in result:

            prediction = result["prediction"][0]

            st.subheader(f"Prediction Probability: {prediction:.3f}")

            if prediction > 0.5:
                st.error("🔴 Malignant Tumor Detected")
            else:
                st.success("🟢 Benign Tumor")

        else:
            st.error("API did not return prediction")

    except Exception as e:

        st.error("Connection Error")
        st.write(str(e))
