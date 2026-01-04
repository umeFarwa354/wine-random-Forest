
import streamlit as st
import numpy as np
import pickle
from sklearn.datasets import load_wine

# Load trained model
with open("wine_rf_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load dataset (for feature names & classes)
wine = load_wine()

st.title("🍷 Wine Classification App")
st.write("Random Forest Model (Pre-trained)")

# Input fields
inputs = []
for feature in wine.feature_names:
    value = st.number_input(feature, value=0.0)
    inputs.append(value)

# Predict button
if st.button("Predict"):
    input_data = np.array([inputs])
    prediction = model.predict(input_data)[0]
    class_name = wine.target_names[prediction]

    st.success(f"✅ Predicted Wine Class: **{class_name}**")
