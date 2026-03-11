import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Page settings
st.set_page_config(
    page_title="Iris ML Predictor",
    page_icon="🌸",
    layout="wide"
)

# Load model safely
try:
    model = joblib.load("iris_model.pkl")
    encoder = joblib.load("label_encoder.pkl")
except Exception as e:
    st.error("Error loading model files. Make sure the .pkl files are in the same folder.")
    st.stop()

# Title
st.title("🌸 Iris Flower Species Predictor")
st.write("A Machine Learning web app that predicts the species of an Iris flower based on its measurements.")

st.divider()

# Layout
col1, col2 = st.columns([1,2])

with col1:
    st.subheader("🌿 Flower Measurements")

    sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.4)
    sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.4)
    petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 4.2)
    petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 1.3)

    predict = st.button("🔍 Predict Species", use_container_width=True)

with col2:
    if predict:

        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        prediction = model.predict(features)
        probabilities = model.predict_proba(features)

        species = encoder.inverse_transform(prediction)[0]
        confidence = np.max(probabilities) * 100

        st.subheader("🌺 Prediction Result")

        m1, m2 = st.columns(2)

        with m1:
            st.metric("Predicted Species", species)

        with m2:
            st.metric("Confidence", f"{confidence:.2f}%")

        st.divider()

        st.subheader("📊 Feature Importance")

        importance = model.feature_importances_
        feature_names = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]

        df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        }).sort_values("Importance", ascending=True)

        st.bar_chart(df.set_index("Feature"))

st.divider()
st.caption("Built using Streamlit and a trained Random Forest model on the Iris dataset.")