import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Paddy Blast Risk Classifier", page_icon="🌾")

# Load the saved Random Forest pipeline
model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
model = joblib.load(model_path)

st.title("Paddy Blast Risk Classifier")
st.subheader("AI-Based Farm Advisory System")
st.write(
    "Enter weekly weather conditions and rice variety to estimate Paddy Blast disease risk."
)

# Input section
humidity = st.slider("Humidity (%)", min_value=30.0, max_value=100.0, value=80.0, step=0.5)
leaf_wetness = st.slider("Leaf Wetness Hours", min_value=0.0, max_value=24.0, value=10.0, step=0.5)
temperature = st.slider("Temperature (°C)", min_value=10.0, max_value=45.0, value=26.0, step=0.5)
rainfall_days = st.slider("Rainfall Days", min_value=0, max_value=7, value=3, step=1)
variety = st.selectbox(
    "Rice Variety",
    ["Basmati-370", "Swarna", "IR-64", "Sahbhagi Dhan"],
)

# Seasonal range check (typical Kharif paddy season assumptions)
out_of_range = []
if not (55.0 <= humidity <= 98.0):
    out_of_range.append("Humidity (expected 55% – 98%)")
if not (1.0 <= leaf_wetness <= 20.0):
    out_of_range.append("Leaf Wetness Hours (expected 1 – 20 hrs)")
if not (18.0 <= temperature <= 36.0):
    out_of_range.append("Temperature (expected 18°C – 36°C)")

if st.button("Predict Disease Risk"):
    if out_of_range:
        st.warning(
            "Out-of-season / unusual weather input detected: "
            + ", ".join(out_of_range)
            + ". The prediction below may be unreliable outside the defined seasonal range."
        )

    input_data = pd.DataFrame(
        [
            {
                "Humidity": humidity,
                "Leaf_Wetness_Hours": leaf_wetness,
                "Temperature": temperature,
                "Rainfall_Days": rainfall_days,
                "Variety": variety,
            }
        ]
    )

    prediction = model.predict(input_data)[0]

    if prediction == "Low":
        st.success("Predicted Risk Level: LOW RISK")
        st.info(
            "Spray Advice: Disease risk appears low under the entered conditions. "
            "Continue regular crop monitoring."
        )
    elif prediction == "Medium":
        st.warning("Predicted Risk Level: MEDIUM RISK")
        st.info(
            "Spray Advice: Conditions may favour disease development. "
            "Monitor crops carefully and consult local agricultural guidance."
        )
    else:
        st.error("Predicted Risk Level: HIGH RISK")
        st.info(
            "Spray Advice: Conditions are favourable for disease development. "
            "Consider fungicide application according to local agricultural recommendations."
        )

st.caption(
    "Disclaimer: This is an educational advisory tool based on simulated data, not a substitute "
    "for expert agricultural diagnosis. Always follow local agricultural extension guidance."
)
