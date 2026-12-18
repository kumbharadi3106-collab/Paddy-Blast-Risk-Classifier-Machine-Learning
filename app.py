import os
import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Paddy Blast Risk Classifier",
    page_icon="🌾",
    layout="centered",
)

base_dir = os.path.dirname(__file__)


@st.cache_resource
def load_model():
    model_path = os.path.join(base_dir, "model.pkl")
    try:
        return joblib.load(model_path)
    except Exception:
        # Fallback if model.pkl was pickled in a different Python/scikit-learn version
        df = pd.read_csv(os.path.join(base_dir, "dataset.csv"))
        X = df[["Humidity", "Leaf_Wetness_Hours", "Temperature", "Rainfall_Days", "Variety"]]
        y = df["Risk_Level"]

        preprocessor = ColumnTransformer(
            transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), ["Variety"])],
            remainder="passthrough",
        )
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)),
            ]
        )
        pipeline.fit(X, y)
        return pipeline


model = load_model()

# Sidebar with project info and seasonal reference
with st.sidebar:
    st.header("About This App")
    st.write(
        "Predicts weekly Paddy Blast disease risk using a "
        "Random Forest model trained on simulated field-week data."
    )
    st.subheader("Normal Seasonal Ranges")
    st.markdown(
        "- **Humidity:** 55% – 98%\n"
        "- **Leaf Wetness:** 1 – 20 hrs/day\n"
        "- **Temperature:** 18°C – 36°C\n"
        "- **Rainfall Days:** 0 – 7 days/week"
    )
    st.info("Inputs outside these ranges will trigger a seasonal warning.")

# Header
st.title("🌾 Paddy Blast Risk Classifier")
st.subheader("AI-Based Farm Advisory System")
st.write(
    "Adjust the weekly weather conditions and select your rice variety below to "
    "check the estimated Paddy Blast disease risk."
)

st.divider()

# Input section in clean 2-column layout
st.markdown("### Weekly Weather & Crop Inputs")

col1, col2 = st.columns(2)

with col1:
    humidity = st.slider(
        "Humidity (%)", min_value=30.0, max_value=100.0, value=80.0, step=0.5
    )
    temperature = st.slider(
        "Temperature (°C)", min_value=10.0, max_value=45.0, value=26.0, step=0.5
    )

with col2:
    leaf_wetness = st.slider(
        "Leaf Wetness Hours", min_value=0.0, max_value=24.0, value=10.0, step=0.5
    )
    rainfall_days = st.slider(
        "Rainfall Days", min_value=0, max_value=7, value=3, step=1
    )

variety = st.selectbox(
    "Rice Variety",
    [
        "Basmati-370",
        "Pusa Basmati-1121",
        "Swarna",
        "Samba Mahsuri",
        "IR-64",
        "MTU-1010",
        "Sahbhagi Dhan",
        "DRR Dhan 44",
    ],
)

# Seasonal range check (typical Kharif paddy season assumptions)
out_of_range = []
if not (55.0 <= humidity <= 98.0):
    out_of_range.append("Humidity (expected 55% – 98%)")
if not (1.0 <= leaf_wetness <= 20.0):
    out_of_range.append("Leaf Wetness Hours (expected 1 – 20 hrs)")
if not (18.0 <= temperature <= 36.0):
    out_of_range.append("Temperature (expected 18°C – 36°C)")

st.divider()

if st.button("Predict Disease Risk", type="primary", use_container_width=True):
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

    st.markdown("### Prediction & Spray Advisory")

    if prediction == "Low":
        st.success("**Predicted Risk Level: LOW RISK**")
        st.info(
            "**Spray Advice:** Disease risk appears low under the entered conditions. "
            "Continue regular crop monitoring."
        )
    elif prediction == "Medium":
        st.warning("**Predicted Risk Level: MEDIUM RISK**")
        st.info(
            "**Spray Advice:** Conditions may favour disease development. "
            "Monitor crops carefully and consult local agricultural guidance."
        )
    else:
        st.error("**Predicted Risk Level: HIGH RISK**")
        st.info(
            "**Spray Advice:** Conditions are favourable for disease development. "
            "Consider fungicide application according to local agricultural recommendations."
        )

st.divider()
st.caption(
    "Disclaimer: This is an educational advisory tool based on simulated data, not a substitute "
    "for expert agricultural diagnosis. Always follow local agricultural extension guidance."
)
