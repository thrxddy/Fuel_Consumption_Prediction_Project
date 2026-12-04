# Vehicle Fuel Consumption Prediction

A beginner-friendly Machine Learning web dashboard that predicts vehicle fuel consumption and displays exploratory analysis graphs.

## Included
- `data/fuel_consumption_dataset_500.csv` — 500 synthetic example records
- `models/fuel_consumption_model.joblib` — trained Random Forest regression pipeline
- `models/evaluation_metrics.json` — held-out evaluation metrics
- `graphs/` — five sample analysis graphs
- `app.py` — Streamlit web application
- `requirements.txt` — Python dependencies

## Run locally

1. Install Python 3.10 or newer.
2. Extract this ZIP and open a terminal in the project folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the webpage:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually `http://localhost:8501`).

## Dataset columns
- `engine_size_l`
- `cylinders`
- `vehicle_weight_kg`
- `horsepower`
- `average_city_speed_kmh`
- `average_highway_speed_kmh`
- `traffic_level`
- `air_conditioning`
- `tire_pressure_psi`
- `vehicle_age_years`
- `fuel_type`
- `transmission`
- `fuel_consumption_l_per_100km` (prediction target)

## Model
Random Forest Regressor with one-hot encoding for categorical columns. The included model uses an 80/20 train/test split with random state 42.

Evaluation on the held-out test split:
- MAE: 0.678 L/100 km
- RMSE: 0.837 L/100 km
- R²: 0.823

## Important dataset note
The 500-row dataset is **synthetic demonstration data**, generated for this project. It is not measured vehicle telemetry and must not be used for vehicle safety, emissions compliance, purchasing decisions, or other real-world conclusions. Model scores measure performance on this generated dataset only. For a serious research project, replace it with a documented real-world dataset and validate it on independent data.

## Custom CSV upload
The dashboard accepts a CSV with the same feature column names. For prediction, the uploaded data should contain the feature columns; for target-based charts and evaluation it should also contain `fuel_consumption_l_per_100km`.
