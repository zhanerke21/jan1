"""
Конфигурация проекта ML-прогнозирования последствий землетрясений.
"""
import os
from pathlib import Path

# Базовый путь проекта
BASE_DIR = Path(__file__).resolve().parent.parent

# Пути для данных и моделей
DATA_DIR = BASE_DIR.parent / "data"
MODELS_DIR = BASE_DIR.parent / "models"
LOGS_DIR = BASE_DIR.parent / "logs"

# Создание директорий
for d in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Города для мониторинга (координаты из реальных данных)
CITIES = {
    "Almaty": {
        "country": "Kazakhstan",
        "latitude": 43.2565,
        "longitude": 76.9286,
        "population": 2000000,
        "gdp_per_capita": 9500.0,
    },
    "Chengdu": {
        "country": "China",
        "latitude": 30.5728,
        "longitude": 104.0668,
        "population": 16330000,
        "gdp_per_capita": 15000.0,
    },
    "Xian": {
        "country": "China",
        "latitude": 34.2688,
        "longitude": 108.9458,
        "population": 12950000,
        "gdp_per_capita": 13000.0,
    },
}

# Районы городов (демо-данные на основе реальных)
DISTRICTS = {
    # Алматы районы
    101: {"city": "Almaty", "name": "Bostandyk", "population": 300000, "building_count": 15000, "soil_type": "soft_clay"},
    102: {"city": "Almaty", "name": "Almaly", "population": 250000, "building_count": 12000, "soil_type": "alluvial"},
    103: {"city": "Almaty", "name": "Medeu", "population": 200000, "building_count": 10000, "soil_type": "rocky"},
    104: {"city": "Almaty", "name": "Turksib", "population": 280000, "building_count": 14000, "soil_type": "soft_clay"},
    105: {"city": "Almaty", "name": "Zhetysu", "population": 220000, "building_count": 11000, "soil_type": "alluvial"},
    106: {"city": "Almaty", "name": "Nauryzbay", "population": 180000, "building_count": 9000, "soil_type": "soft_clay"},
    107: {"city": "Almaty", "name": "Alatau", "population": 260000, "building_count": 13000, "soil_type": "alluvial"},
    # Чэнду районы
    201: {"city": "Chengdu", "name": "Jinjiang", "population": 900000, "building_count": 45000, "soil_type": "alluvial"},
    202: {"city": "Chengdu", "name": "Qingyang", "population": 850000, "building_count": 42000, "soil_type": "soft_clay"},
    203: {"city": "Chengdu", "name": "Jinniu", "population": 1200000, "building_count": 60000, "soil_type": "alluvial"},
    204: {"city": "Chengdu", "name": "Wuhou", "population": 1100000, "building_count": 55000, "soil_type": "soft_clay"},
    205: {"city": "Chengdu", "name": "Chenghua", "population": 1000000, "building_count": 50000, "soil_type": "alluvial"},
    206: {"city": "Chengdu", "name": "Longquanyi", "population": 800000, "building_count": 40000, "soil_type": "rocky"},
    # Сиань районы
    301: {"city": "Xian", "name": "Xincheng", "population": 700000, "building_count": 35000, "soil_type": "loess"},
    302: {"city": "Xian", "name": "Beilin", "population": 800000, "building_count": 40000, "soil_type": "loess"},
    303: {"city": "Xian", "name": "Lianhu", "population": 750000, "building_count": 37000, "soil_type": "alluvial"},
    304: {"city": "Xian", "name": "Yanta", "population": 1200000, "building_count": 60000, "soil_type": "soft_clay"},
    305: {"city": "Xian", "name": "Baqiao", "population": 600000, "building_count": 30000, "soil_type": "alluvial"},
}

# Параметры моделей ML
MODEL_PARAMS = {
    "mortality_classifier": {
        "n_estimators": 100,
        "max_depth": 6,
        "learning_rate": 0.1,
        "scale_pos_weight": 10,  # для дисбаланса
    },
    "mortality_regressor": {
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_estimators": 200,
        "max_depth": 6,
    },
    "damage_regressor": {
        "max_depth": 6,
        "eta": 0.1,
        "n_estimators": 200,
    },
    "buildings_regressor": {
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_estimators": 200,
        "max_depth": 6,
    },
}

# Параметры ETL
INFLUENCE_RADIUS_KM = 100  # радиус влияния землетрясения (км)

# Soil factor для расчёта интенсивности
SOIL_FACTOR = {
    "soft_clay": 1.0,
    "alluvial": 0.8,
    "loess": 0.7,
    "rocky": 0.5,
}

# API ключи (заменить на реальные)
USGS_API_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
SENTINEL_HUB_CLIENT_ID = os.getenv("SENTINEL_HUB_CLIENT_ID", "")
SENTINEL_HUB_CLIENT_SECRET = os.getenv("SENTINEL_HUB_CLIENT_SECRET", "")
TWITTER_BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN", "")
WEIBO_API_KEY = os.getenv("WEIBO_API_KEY", "")

# Параметры валидации
CV_FOLDS = 5
RANDOM_SEED = 42

# Пороги для алертов
ALERT_FATALITIES_THRESHOLD = 10
ALERT_ECON_LOSS_THRESHOLD = 1_000_000  # USD
