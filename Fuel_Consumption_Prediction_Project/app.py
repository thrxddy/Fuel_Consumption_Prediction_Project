import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "fuel_consumption_dataset_500.csv"
MODEL_PATH = ROOT / "models" / "fuel_consumption_model.joblib"
TARGET = "fuel_consumption_l_per_100km"

st.set_page_config(page_title="Fuel Consumption Predictor", page_icon="🚗", layout="wide")
st.title("🚗 Vehicle Fuel Consumption Prediction")
st.caption("Machine Learning regression dashboard | Educational prototype using a synthetic 500-row dataset")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
default_df = load_data()

st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload your own CSV (optional)", type=["csv"])
if uploaded is not None:
    data = pd.read_csv(uploaded)
    st.sidebar.success("Uploaded dataset loaded.")
else:
    data = default_df.copy()
    st.sidebar.info("Using included 500-record sample dataset.")

st.sidebar.caption("For custom CSVs, keep the same feature columns as the included dataset.")

required_features = [c for c in default_df.columns if c != TARGET]
missing = [c for c in required_features if c not in data.columns]
if missing:
    st.error("Your CSV is missing required columns: " + ", ".join(missing))
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Data Analysis", "Predict", "Model Evaluation"])

with tab1:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", f"{len(data):,}")
    c2.metric("Features", str(len(required_features)))
    c3.metric("Average consumption", f"{data[TARGET].mean():.2f} L/100 km" if TARGET in data else "Not supplied")
    c4.metric("Fuel types", str(data["fuel_type"].nunique()))
    st.write("### Dataset preview")
    st.dataframe(data.head(20), use_container_width=True)
    st.write("### Summary statistics")
    st.dataframe(data.describe(include="all").T, use_container_width=True)

with tab2:
    st.subheader("Exploratory data analysis")
    if TARGET in data.columns:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots()
            ax.hist(data[TARGET].dropna(), bins=24, edgecolor="black")
            ax.set_title("Fuel consumption distribution")
            ax.set_xlabel("L/100 km")
            ax.set_ylabel("Records")
            st.pyplot(fig)
        with col2:
            avg = data.groupby("fuel_type")[TARGET].mean().sort_values()
            fig, ax = plt.subplots()
            avg.plot(kind="bar", ax=ax)
            ax.set_title("Average consumption by fuel type")
            ax.set_ylabel("L/100 km")
            ax.tick_params(axis="x", rotation=0)
            st.pyplot(fig)
        fig, ax = plt.subplots()
        for fuel, group in data.groupby("fuel_type"):
            ax.scatter(group["engine_size_l"], group[TARGET], alpha=.55, label=fuel)
        ax.set_title("Engine size vs fuel consumption")
        ax.set_xlabel("Engine size (L)")
        ax.set_ylabel("L/100 km")
        ax.legend()
        st.pyplot(fig)
        numeric_corr = data.select_dtypes(include="number").corr()
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(numeric_corr, aspect="auto")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(numeric_corr.columns)))
        ax.set_xticklabels(numeric_corr.columns, rotation=90)
        ax.set_yticks(range(len(numeric_corr.columns)))
        ax.set_yticklabels(numeric_corr.columns)
        ax.set_title("Feature correlation heatmap")
        st.pyplot(fig)
    else:
        st.warning(f"Target column '{TARGET}' is not present. Add it to see target-based charts.")

with tab3:
    st.subheader("Predict fuel consumption for a vehicle")
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        with a:
            engine = st.number_input("Engine size (L)", 1.0, 8.0, 2.0, .1)
            cylinders = st.selectbox("Cylinders", [3, 4, 5, 6, 8, 10, 12], index=1)
            weight = st.number_input("Vehicle weight (kg)", 700, 4000, 1500, 50)
            hp = st.number_input("Horsepower", 40, 700, 150, 5)
        with b:
            city = st.number_input("Average city speed (km/h)", 5.0, 100.0, 30.0)
            highway = st.number_input("Average highway speed (km/h)", 10.0, 160.0, 80.0)
            traffic = st.selectbox("Traffic level", ["Low", "Medium", "High"])
            ac = st.selectbox("Air conditioning", ["Off", "On"])
        with c:
            pressure = st.number_input("Tire pressure (PSI)", 15.0, 50.0, 32.0)
            age = st.number_input("Vehicle age (years)", 0, 40, 5)
            fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "Hybrid"])
            transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        submitted = st.form_submit_button("Predict consumption")
    if submitted:
        row = pd.DataFrame([{
            "engine_size_l": engine, "cylinders": cylinders,
            "vehicle_weight_kg": weight, "horsepower": hp,
            "average_city_speed_kmh": city, "average_highway_speed_kmh": highway,
            "traffic_level": traffic, "air_conditioning": ac,
            "tire_pressure_psi": pressure, "vehicle_age_years": age,
            "fuel_type": fuel, "transmission": transmission
        }])
        result = float(model.predict(row)[0])
        st.success(f"Estimated fuel consumption: {result:.2f} L/100 km")
        st.caption("This is a model estimate for learning purposes, not a certified vehicle measurement.")

with tab4:
    st.subheader("Model evaluation")
    if TARGET in data.columns and len(data) >= 10:
        X = data[required_features]
        y = data[TARGET]
        _, X_test, _, y_test = train_test_split(X, y, test_size=.2, random_state=42)
        predictions = model.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"{mae:.3f}")
        m2.metric("RMSE", f"{rmse:.3f}")
        m3.metric("R² score", f"{r2:.3f}")
        fig, ax = plt.subplots()
        ax.scatter(y_test, predictions, alpha=.65)
        low, high = min(y_test.min(), predictions.min()), max(y_test.max(), predictions.max())
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set_xlabel("Actual (L/100 km)")
        ax.set_ylabel("Predicted (L/100 km)")
        ax.set_title("Actual vs predicted")
        st.pyplot(fig)
    else:
        st.warning("Add a target column and at least 10 records to calculate evaluation metrics.")

st.divider()
st.caption("Project note: the included dataset is synthetically generated for demonstration. Replace it with a properly sourced, validated dataset before making real-world claims.")
