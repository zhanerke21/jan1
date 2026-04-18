"""
Конфигурация проекта прогнозирования последствий землетрясений.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Базовые пути
BASE_DIR = Path(__file__).resolve().parent.parent  # earthquake_predictor/
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "earthquake_system.db"
LOGS_DIR = BASE_DIR / "logs"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

for d in [DATA_DIR, MODELS_DIR, LOGS_DIR, STATIC_DIR, TEMPLATES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Города для мониторинга
CITIES = {
    "almaty": {
        "city_id": 1,
        "city_name": "Almaty",
        "country": "Kazakhstan",
        "latitude": 43.2565,
        "longitude": 76.9286,
        "population": 2000000,
        "timezone": "Asia/Almaty",
    },
    "chengdu": {
        "city_id": 2,
        "city_name": "Chengdu",
        "country": "China",
        "latitude": 30.5728,
        "longitude": 104.0668,
        "population": 16330000,
        "timezone": "Asia/Shanghai",
    },
}

# Районы городов (реальные данные)
DISTRICTS = {
    # Алматы - 7 реальных районов
    1: {"district_id": 1, "city_id": 1, "name": "Bostandyk", "lat": 43.2300, "lon": 76.9100,
        "population": 310000, "building_count": 18500, "soil_type": "alluvial", "vulnerability": 0.4},
    2: {"district_id": 2, "city_id": 1, "name": "Almaly", "lat": 43.2500, "lon": 76.9300,
        "population": 260000, "building_count": 15200, "soil_type": "soft_clay", "vulnerability": 0.6},
    3: {"district_id": 3, "city_id": 1, "name": "Medeu", "lat": 43.2200, "lon": 76.9700,
        "population": 190000, "building_count": 11000, "soil_type": "rocky", "vulnerability": 0.3},
    4: {"district_id": 4, "city_id": 1, "name": "Turksib", "lat": 43.2800, "lon": 76.9800,
        "population": 290000, "building_count": 17000, "soil_type": "alluvial", "vulnerability": 0.5},
    5: {"district_id": 5, "city_id": 1, "name": "Zhetysu", "lat": 43.2900, "lon": 76.8900,
        "population": 230000, "building_count": 13500, "soil_type": "soft_clay", "vulnerability": 0.55},
    6: {"district_id": 6, "city_id": 1, "name": "Nauryzbay", "lat": 43.3200, "lon": 76.8200,
        "population": 185000, "building_count": 10500, "soil_type": "alluvial", "vulnerability": 0.45},
    7: {"district_id": 7, "city_id": 1, "name": "Alatau", "lat": 43.3100, "lon": 76.8700,
        "population": 270000, "building_count": 15800, "soil_type": "soft_clay", "vulnerability": 0.5},
    # Чэнду - 6 реальных районов
    8: {"district_id": 8, "city_id": 2, "name": "Jinjiang", "lat": 30.6500, "lon": 104.0800,
        "population": 920000, "building_count": 48000, "soil_type": "alluvial", "vulnerability": 0.35},
    9: {"district_id": 9, "city_id": 2, "name": "Qingyang", "lat": 30.6700, "lon": 104.0500,
        "population": 870000, "building_count": 45000, "soil_type": "soft_clay", "vulnerability": 0.4},
    10: {"district_id": 10, "city_id": 2, "name": "Jinniu", "lat": 30.6900, "lon": 104.0400,
        "population": 1250000, "building_count": 62000, "soil_type": "alluvial", "vulnerability": 0.3},
    11: {"district_id": 11, "city_id": 2, "name": "Wuhou", "lat": 30.6200, "lon": 104.0400,
        "population": 1150000, "building_count": 58000, "soil_type": "soft_clay", "vulnerability": 0.35},
    12: {"district_id": 12, "city_id": 2, "name": "Chenghua", "lat": 30.6600, "lon": 104.1200,
        "population": 1050000, "building_count": 52000, "soil_type": "alluvial", "vulnerability": 0.3},
    13: {"district_id": 13, "city_id": 2, "name": "Longquanyi", "lat": 30.5600, "lon": 104.2700,
        "population": 850000, "building_count": 42000, "soil_type": "rocky", "vulnerability": 0.25},
}

# Параметры моделей ML
MODEL_PARAMS = {
    "fatalities_classifier": {
        "n_estimators": 200,
        "max_depth": 8,
        "learning_rate": 0.05,
        "scale_pos_weight": 15,
        "random_state": 42,
    },
    "fatalities_regressor": {
        "n_estimators": 300,
        "max_depth": 7,
        "learning_rate": 0.03,
        "random_state": 42,
    },
    "economic_loss_regressor": {
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.05,
        "random_state": 42,
    },
    "buildings_regressor": {
        "n_estimators": 300,
        "max_depth": 7,
        "learning_rate": 0.03,
        "random_state": 42,
    },
}

# API endpoints (реальные источники)
USGS_API = "https://earthquake.usgs.gov/fdsnws/event/1/query"
NOAA_API = "https://www.ncei.noaa.gov/access/services/search/v1?dataset=significant-earthquakes"

# Параметры ETL
INFLUENCE_RADIUS_KM = 150
SOIL_FACTOR = {
    "soft_clay": 1.2,
    "alluvial": 1.0,
    "rocky": 0.6,
    "loess": 0.8,
    "fill": 1.4,
}

# Пороги алертов
ALERT_FATALITIES = 10
ALERT_ECONOMIC_LOSS = 1_000_000  # USD

# Настройки логирования
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

# ML настройки
TEST_SIZE = 0.2
CV_FOLDS = 5
RANDOM_STATE = 42
