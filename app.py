import logging
import math
import pickle
import time
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import xgboost  

# logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

class PricingModel:
    
    
    def __init__(self, model_path: str = "pricing_pipeline.pkl"):
        self.model_path = model_path
        self.pipeline = self._load_pipeline()

    @st.cache_resource(show_spinner=False)
    def _load_pipeline(_self) -> Any:
        try:
            with open(_self.model_path, "rb") as file:
                logging.info(f"Successfully loaded model binary from {_self.model_path}")
                return pickle.load(file)
        except FileNotFoundError:
            logging.error(f"Fatal Error: Binary {_self.model_path} missing.")
            st.error("Application Error: Pricing model binary not found. Train model first.")
            st.stop()

    def predict_single(self, features: Dict[str, Any]) -> Tuple[float, float]:
        try:
            df = pd.DataFrame([features])
            predicted_price = self.pipeline.predict(df)[0]
            base_price = features.get("base_price", 1.0)
            return round(predicted_price, 2), round(predicted_price / base_price, 2)
        except Exception as e:
            logging.error(f"Inference failure: {str(e)}")
            return 0.0, 0.0

    def predict_batch(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(df)


class GeospatialEngine:
   
    
    LOCATIONS = {
        "Connaught Place": (28.6304, 77.2177),
        "IGI Airport (T3)": (28.5562, 77.1000),
        "DLF Cyber City": (28.4906, 77.0886),
        "Noida Sector 18": (28.5708, 77.3206),
        "Vasant Kunj": (28.5292, 77.1557),
        "Hauz Khas": (28.5494, 77.2001)
    }

    @staticmethod
    def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
   
        R = 6371.0;
        
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        
        a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        straight_line_dist = R * c
        
        return straight_line_dist * 1.3 


class DashboardApp:
       
    VEHICLE_TIERS = {
        "Go (Compact)": {"base_fare": 50, "per_km": 12},
        "Premier (Sedan)": {"base_fare": 80, "per_km": 18},
        "XL (SUV)": {"base_fare": 120, "per_km": 25}
    }

    def __init__(self):
        self.model = PricingModel()
        self.geo = GeospatialEngine()
        self._apply_styles()

    def _apply_styles(self):
        st.set_page_config(page_title="Pricing Engine", layout="wide")
        custom_css = """
        <style>
            #MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
            .block-container { padding-top: 2rem; padding-bottom: 2rem; }
            .stButton>button {
                width: 100%; border-radius: 4px; font-weight: bold; 
                background-color: #000000 !important; color: #ffffff !important; 
                border: none; padding: 12px;
            }
            .stButton>button:hover { background-color: #333333 !important; }
            .stSelectbox>div>div, .stTextInput>div>div>input { 
                background-color: #f8f9fa !important; color: #000000 !important; 
                border-radius: 4px; border: none; 
            }
        </style>
        """
        st.markdown(custom_css, unsafe_allow_html=True)

    def _build_payload(self, base_price: float, weather: str, traffic: str) -> Dict[str, Any]:
        demand, supply, time_of_day = 1.0, 0.9, "Midday"
        if traffic == "High (Rush Hour)":
            demand, supply, time_of_day = 2.5, 0.5, "Evening_Rush"
        elif traffic == "Extreme (Event)":
            demand, supply, time_of_day = 3.8, 0.2, "Evening_Rush"

        return {
            "base_price": base_price,
            "demand_level": demand,
            "supply_level": supply,
            "demand_supply_ratio": demand / supply,
            "competitor_price": base_price * 0.95,
            "weather": weather,
            "time_of_day": time_of_day,
            "day_type": "Weekday",
            "local_event": "Concert" if traffic == "Extreme (Event)" else "None"
        }

    def render_live_inference(self):
        col_map, col_ui = st.columns([6, 4], gap="large")
        
        loc_names = list(self.geo.LOCATIONS.keys())

        with col_ui:
            st.markdown("#### Routing & Parameters")
            
            
            pickup = st.selectbox("Pickup Location", loc_names, index=0)
            dropoff = st.selectbox("Dropoff Location", loc_names, index=2)
            
            
            lat1, lon1 = self.geo.LOCATIONS[pickup]
            lat2, lon2 = self.geo.LOCATIONS[dropoff]
            
            
            trip_distance = self.geo.calculate_distance(lat1, lon1, lat2, lon2)
            
            if pickup == dropoff:
                st.warning("Pickup and Dropoff cannot be the same.")
                trip_distance = 0.0

            st.markdown("---")
            ride_type = st.selectbox("Vehicle Tier", list(self.VEHICLE_TIERS.keys()))
            
            sim_col1, sim_col2 = st.columns(2)
            with sim_col1:
                weather = st.selectbox("Weather", ["Clear", "Heavy_Rain", "Extreme_Heat"])
            with sim_col2:
                traffic = st.selectbox("Traffic", ["Normal", "High (Rush Hour)", "Extreme (Event)"])

            if st.button("Execute Inference"):
                if trip_distance == 0.0:
                    st.error("Invalid route parameters.")
                else:
                    with st.spinner("Processing geospatial data and ML inference..."):
                        time.sleep(0.4) 
                        
                        # base price
                        tier_rates = self.VEHICLE_TIERS[ride_type]
                        dynamic_base_price = tier_rates["base_fare"] + (trip_distance * tier_rates["per_km"])
                        
                        payload = self._build_payload(dynamic_base_price, weather, traffic)
                        final_price, multiplier = self.model.predict_single(payload)
                        
                        st.markdown(f"<h1 style='text-align: center;'>INR {final_price:.0f}</h1>", unsafe_allow_html=True)
                        st.caption(f"Distance: {trip_distance:.1f} km | Base: INR {payload['base_price']:.0f} | Surge: {multiplier}x")
                        
                        if multiplier > 1.2:
                            st.error("Surge Active: Pricing optimized for current supply deficit.")

        with col_map:
            st.markdown("#### Live Route Telemetry")
            # pickup and dropoff
            route_df = pd.DataFrame({
                "lat": [lat1, lat2],
                "lon": [lon1, lon2]
            })
            st.map(route_df, zoom=10, height=450)

    def render_batch_simulation(self):
        st.markdown("#### High-Volume Fleet Simulation (500 Requests)")
        
        if st.button("Run Batch Inference"):
            with st.spinner("Generating synthetic fleet data..."):
                time.sleep(0.8)
                
                n_rides = 500
                sim_base = np.random.uniform(150, 500, n_rides)
                sim_demand = np.random.uniform(2.0, 3.5, n_rides)
                sim_supply = np.random.uniform(0.2, 0.5, n_rides)
                
                sim_df = pd.DataFrame({
                    "base_price": sim_base,
                    "demand_level": sim_demand,
                    "supply_level": sim_supply,
                    "demand_supply_ratio": sim_demand / sim_supply,
                    "competitor_price": sim_base * 0.98,
                    "weather": np.random.choice(["Heavy_Rain"], n_rides),
                    "time_of_day": np.random.choice(["Evening_Rush"], n_rides),
                    "day_type": np.random.choice(["Weekday"], n_rides),
                    "local_event": np.random.choice(["None"], n_rides)
                })
                
                static_revenue = sim_base.sum()
                ml_predictions = self.model.predict_batch(sim_df)
                ml_revenue = ml_predictions.sum()
                revenue_lift = ml_revenue - static_revenue
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Static Rule-Based Revenue", f"INR {static_revenue:,.0f}")
                col2.metric("ML Optimized Revenue", f"INR {ml_revenue:,.0f}", f"+{(ml_revenue/static_revenue - 1)*100:.1f}%")
                col3.metric("Profit Lift", f"INR {revenue_lift:,.0f}")
                
                st.markdown("##### Cumulative Revenue Comparison")
                chart_data = pd.DataFrame({
                    "ML Engine": np.cumsum(ml_predictions),
                    "Static Flat-Rate": np.cumsum(sim_base)
                })
                st.area_chart(chart_data, color=["#000000", "#cccccc"])

    def run(self):
        st.title("Dynamic Surge Pricing Engine")
        tab_live, tab_sim = st.tabs(["Live Inference", "Batch Simulation"])
        
        with tab_live:
            self.render_live_inference()
            
        with tab_sim:
            self.render_batch_simulation()

if __name__ == "__main__":
    app = DashboardApp()
    app.run()