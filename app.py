import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Traffic Forecast Engine", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("traffic_forecasting_engine.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("yolo_counts.csv")

model = load_model()
df = load_data()
CENSUS_POPULATION_MAP = {"LOC1": 24038, "LOC2": 151031, "LOC3": 43595, "LOC4": 62875}

st.title("🚦 Urban Traffic Forecasting Engine")

# --- INPUT SECTION (SLIDERS) ---
st.sidebar.header("Input Parameters")
location = st.sidebar.selectbox("Select Location", ["LOC1", "LOC2", "LOC3", "LOC4"])
hour = st.sidebar.slider("Hour of Day", 0, 23, 12)
temp = st.sidebar.slider("Temperature (°C)", 15.0, 45.0, 30.0)
precip = st.sidebar.slider("Precipitation (mm)", 0.0, 100.0, 0.0)
wind = st.sidebar.slider("Wind Speed (km/h)", 0.0, 50.0, 5.0)

# --- SMART DEFAULT CALCULATION ---
# 1. Determine the previous hour temporally
prev_hour = hour - 1 if hour > 0 else 23

# 2. Extract historical data for the selected spatial zone and previous temporal hour
historical_data = df[(df['location_code'] == location) & (df['timestamp_hour'] == prev_hour)]

# 3. Compute the mean volume. Initialize a default fallback if data is missing.
if not historical_data.empty:
    suggested_lag = int(historical_data['total_volume'].mean())
else:
    suggested_lag = 20

# 4. Render intuitive UI context for the user
st.sidebar.info(f"💡 **Historical Context:** {location} typically sees **{suggested_lag}** vehicles at {prev_hour}:00. The slider below defaults to this empirical average.")

# 5. Render the adjustable temporal lag slider
prev_hour_volume = st.sidebar.slider(
    "Adjust Previous Hour Volume:", 
    min_value=0, 
    max_value=200, 
    value=suggested_lag
) 

# --- REPLICATE FEATURE ENGINEERING ---
# Execute the identical spatiotemporal transformations used during XGBoost training
hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)
is_rush_hour = 1 if hour in [7, 8, 9, 17, 18, 19] else 0
is_raining = 1 if precip > 0.5 else 0
pop = CENSUS_POPULATION_MAP.get(location, 0)
pop_rush_factor = pop * is_rush_hour

# Compile the 9-feature input vector
input_df = pd.DataFrame([[
    hour_sin, hour_cos, is_rush_hour, is_raining, 
    pop, pop_rush_factor, temp, wind, prev_hour_volume 
]], columns=[
    'hour_sin', 'hour_cos', 'is_rush_hour', 'is_raining', 
    'population', 'population_rush_factor', 'temperature_celsius', 'wind_speed_kmh', 'traffic_lag_1h'
])

# --- PREDICTION PIPELINE ---
prediction = model.predict(input_df)[0]
st.metric(label="🔮 Predicted Traffic Volume", value=f"{max(0, prediction):.2f} vehicles")

# --- VISUALIZATION DASHBOARD ---
st.subheader("Live Daily Rhythm Analysis")
loc_df = df[df['location_code'] == location].groupby('timestamp_hour')['total_volume'].mean().reset_index()
fig = px.line(loc_df, x='timestamp_hour', y='total_volume')
fig.add_scatter(x=[hour], y=[prediction], mode='markers', marker=dict(color='red', size=15), name="Current Prediction")
st.plotly_chart(fig, use_container_width=True)
