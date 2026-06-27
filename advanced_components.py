# advanced_components.py
# ==========================================================
# Advanced ML Components for SmartTour Streamlit App
# ----------------------------------------------------------
# This module provides optional advanced features:
# - Collaborative Filtering
# - Learning-to-Rank
# - Weather Service
# - Distance Calculator
# - Map Visualizer
# 
# Place this file in the same directory as app.py
# ==========================================================

import os
import logging
import time
import numpy as np
import pandas as pd
import requests
from typing import Dict, List, Tuple, Optional
from math import radians, sin, cos, sqrt, atan2
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor

logger = logging.getLogger(__name__)


def _get_json_with_retry(url: str, *, params: Dict, timeout: int, retries: int = 2):
    """Best-effort GET with small exponential backoff."""
    for attempt in range(retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 200:
                return response.json()
            if response.status_code >= 500 and attempt < retries:
                time.sleep(0.4 * (2 ** attempt))
                continue
            return None
        except requests.RequestException:
            if attempt < retries:
                time.sleep(0.4 * (2 ** attempt))
                continue
            return None
    return None

# Load environment variables from .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed, rely on system env vars


# =========================
# COLLABORATIVE FILTERING
# =========================

class CollaborativeFilteringRecommender:
    """Simplified CF for Streamlit app."""
    
    def __init__(self, n_factors: int = 20):
        self.n_factors = n_factors
        self.user_factors = None
        self.dest_factors = None
        self.user_index = {}
        self.dest_index = {}
        self.reverse_dest_index = {}
    
    def predict_score(self, user_id: str, destination_name: str) -> float:
        """Predict score for user-destination pair."""
        if user_id not in self.user_index or destination_name not in self.dest_index:
            return 0.5  # Default for unknown
        
        u_idx = self.user_index[user_id]
        d_idx = self.dest_index[destination_name]
        
        score = np.dot(self.user_factors[u_idx], self.dest_factors[d_idx])
        return min(max(score / 5.0, 0), 1)


# =========================
# LEARNING-TO-RANK
# =========================

class LearningToRankModel:
    """Simplified LTR for Streamlit app."""
    
    def __init__(self):
        self.model = GradientBoostingRegressor(
            n_estimators=50,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
    
    def predict(self, dest_row: pd.Series, user_input: Dict, cf_score: float = None) -> float:
        """Predict ranking score."""
        if not self.is_trained:
            return 0.5  # Default if not trained
        
        features = self._prepare_features(dest_row, user_input, cf_score)
        
        try:
            features_scaled = self.scaler.transform(features.reshape(1, -1))
            score = self.model.predict(features_scaled)[0]
            return float(np.clip(score, 0, 1))
        except Exception as exc:
            logger.warning("LTR model prediction failed: %s", exc)
            return 0.5
    
    def _prepare_features(self, dest_row: pd.Series, user_input: Dict, cf_score: float) -> np.ndarray:
        """Extract features."""
        features = []
        
        # Destination features
        features.append(dest_row.get('popularity_score', 5) / 10)
        features.append(dest_row.get('safety_rating', 5) / 10)
        features.append(dest_row.get('accessibility_score', 2) / 3)
        
        # User match features
        budget_level = user_input.get('budget_level', 'mid')
        if budget_level == 'budget':
            budget_avail = 1 if pd.notna(dest_row.get('budget_daily_min')) else 0
        elif budget_level == 'mid':
            budget_avail = 1 if pd.notna(dest_row.get('mid_daily_min')) else 0
        else:
            budget_avail = 1 if pd.notna(dest_row.get('lux_daily_min')) else 0
        features.append(budget_avail)
        
        # CF score
        features.append(cf_score if cf_score is not None else 0.5)
        
        return np.array(features)


# =========================
# WEATHER SERVICE
# =========================

class WeatherService:
    """Weather data service with fallback."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENWEATHERMAP_API_KEY", "")
        self.base_url = "https://api.openweathermap.org/data/2.5"
        self.cache = {}

    def _has_valid_api_key(self) -> bool:
        if not self.api_key:
            return False
        lowered = str(self.api_key).strip().lower()
        invalid_values = {
            "your_api_key_here",
            "your_openweathermap_key_here",
            "changeme",
        }
        return lowered not in invalid_values
    
    def get_current_weather(self, lat: float, lon: float) -> Dict:
        """Get current weather for coordinates."""
        cache_key = f"{lat:.2f},{lon:.2f}"
        
        if cache_key in self.cache:
            return self.cache[cache_key]

        if not self._has_valid_api_key():
            return self._get_fallback_weather(lat, lon)
        
        try:
            url = f"{self.base_url}/weather"
            params = {
                'lat': lat,
                'lon': lon,
                'appid': self.api_key,
                'units': 'metric'
            }
            data = _get_json_with_retry(url, params=params, timeout=5, retries=2)
            if data:
                weather_info = {
                    'temperature': data['main']['temp'],
                    'feels_like': data['main']['feels_like'],
                    'humidity': data['main']['humidity'],
                    'description': data['weather'][0]['description'],
                    'wind_speed': data['wind']['speed'],
                }
                self.cache[cache_key] = weather_info
                return weather_info
            else:
                return self._get_fallback_weather(lat, lon)
                
        except Exception:
            return self._get_fallback_weather(lat, lon)
    
    def _get_fallback_weather(self, lat: float, lon: float) -> Dict:
        """Provide estimated weather."""
        from datetime import datetime
        month = datetime.now().month
        
        # Simple heuristic based on latitude and season
        if lat > 25:  # Northern India
            if month in [12, 1, 2]:
                temp = 15
                desc = "Clear sky"
            elif month in [3, 4, 5]:
                temp = 30
                desc = "Sunny"
            elif month in [6, 7, 8, 9]:
                temp = 28
                desc = "Rainy"
            else:
                temp = 22
                desc = "Partly cloudy"
        else:  # Southern India
            if month in [12, 1, 2]:
                temp = 25
                desc = "Pleasant"
            elif month in [6, 7, 8]:
                temp = 27
                desc = "Monsoon"
            else:
                temp = 28
                desc = "Warm"
        
        return {
            'temperature': temp,
            'feels_like': temp + 2,
            'humidity': 60,
            'description': desc,
            'wind_speed': 10,
            'estimated': True
        }
    
    def get_weather_score(self, weather_data: Dict) -> float:
        """Score weather favorability (0-1)."""
        temp = weather_data.get('temperature', 25)
        humidity = weather_data.get('humidity', 60)
        description = weather_data.get('description', '').lower()
        
        # Temperature score (ideal 20-28°C)
        if 20 <= temp <= 28:
            temp_score = 1.0
        elif 15 <= temp <= 35:
            temp_score = 0.7
        else:
            temp_score = 0.4
        
        # Humidity score (prefer 40-70%)
        if 40 <= humidity <= 70:
            humidity_score = 1.0
        elif 30 <= humidity <= 80:
            humidity_score = 0.7
        else:
            humidity_score = 0.5
        
        # Weather condition score
        if 'clear' in description or 'sunny' in description:
            condition_score = 1.0
        elif 'cloud' in description:
            condition_score = 0.8
        elif 'rain' in description or 'drizzle' in description:
            condition_score = 0.4
        elif 'storm' in description or 'thunder' in description:
            condition_score = 0.2
        else:
            condition_score = 0.7
        
        return (temp_score * 0.4 + humidity_score * 0.2 + condition_score * 0.4)


# =========================
# DISTANCE CALCULATOR
# =========================

class DistanceCalculator:
    """Calculate distances and travel times."""
    
    @staticmethod
    def haversine_distance(lat1: float, lon1: float, 
                          lat2: float, lon2: float) -> float:
        """Calculate great-circle distance in kilometers."""
        R = 6371.0  # Earth's radius in km
        
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * atan2(sqrt(a), sqrt(1-a))
        
        distance = R * c
        return distance
    
    @staticmethod
    def estimate_travel_time(distance_km: float, 
                            mode: str = 'road',
                            terrain: str = 'hilly') -> Dict:
        """Estimate travel time."""
        speeds = {
            'road': {'flat': 60, 'hilly': 40, 'mountainous': 30},
            'train': {'flat': 80, 'hilly': 60, 'mountainous': 50},
        }
        
        avg_speed = speeds.get(mode, {}).get(terrain, 40)
        
        # Add buffer time
        if mode == 'road':
            buffer_hours = (distance_km / 200) * 0.5
        else:
            buffer_hours = 1.0
        
        travel_hours = (distance_km / avg_speed) + buffer_hours
        
        return {
            'distance_km': distance_km,
            'mode': mode,
            'estimated_hours': round(travel_hours, 1),
            'estimated_time': f"{int(travel_hours)}h {int((travel_hours % 1) * 60)}min"
        }


# =========================
# MAP VISUALIZER
# =========================

class MapVisualizer:
    """Generate map data for visualization."""
    
    @staticmethod
    def create_route_data(destinations: List[str], df: pd.DataFrame) -> Dict:
        """Create route data for multi-destination trips."""
        waypoints = []
        total_distance = 0
        
        for i, dest_name in enumerate(destinations):
            # Prefer unique route key when available ("Destination - State"),
            # fallback to destination_name for backward compatibility.
            if 'route_key' in df.columns:
                dest_row = df[df['route_key'] == dest_name]
            else:
                dest_row = pd.DataFrame()

            if len(dest_row) == 0:
                dest_row = df[df['destination_name'] == dest_name]
            
            if len(dest_row) == 0:
                continue
            
            dest_row = dest_row.iloc[0]
            lat = dest_row.get('coordinates.latitude', dest_row.get('latitude'))
            lon = dest_row.get('coordinates.longitude', dest_row.get('longitude'))
            
            if pd.isna(lat) or pd.isna(lon):
                continue
            
            waypoint = {
                'order': i + 1,
                'name': dest_name,
                'lat': float(lat),
                'lng': float(lon),
                'state': dest_row.get('state', 'Unknown')
            }
            
            # Calculate distance from previous point
            if waypoints:
                prev_lat = waypoints[-1]['lat']
                prev_lon = waypoints[-1]['lng']
                
                dist = DistanceCalculator.haversine_distance(
                    prev_lat, prev_lon, lat, lon
                )
                
                waypoint['distance_from_prev'] = round(dist, 1)
                total_distance += dist
            
            waypoints.append(waypoint)
        
        return {
            'waypoints': waypoints,
            'total_distance_km': round(total_distance, 1),
            'estimated_travel_time': DistanceCalculator.estimate_travel_time(
                total_distance, mode='road', terrain='hilly'
            )
        }


# Export classes
__all__ = [
    'CollaborativeFilteringRecommender',
    'LearningToRankModel',
    'WeatherService',
    'DistanceCalculator',
    'MapVisualizer'
]
