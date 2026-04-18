"""
Модуль для расчёта признаков (feature engineering).
Реализует все формулы из раздела 4 промпта.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime
import logging

from src.config import SOIL_FACTOR, CITIES

logger = logging.getLogger(__name__)


def calculate_population_density(population: int, area_km2: float) -> float:
    """
    Расчёт плотности населения (чел/км²).

    Args:
        population: Население района
        area_km2: Площадь района (км²)

    Returns:
        Плотность населения
    """
    if area_km2 <= 0:
        # Оценка площади по населению (средняя плотность ~5000 чел/км² для городов)
        area_km2 = population / 5000.0
    return round(population / area_km2, 2)


def calculate_gdp_ratio(gdp_per_capita: float, max_gdp: float = 15000.0) -> float:
    """
    Расчёт нормализованного GDP ratio.

    Args:
        gdp_per_capita: ВВП на душу населения
        max_gdp: Максимальный GDP для нормализации

    Returns:
        Нормализованный GDP ratio (0-1)
    """
    return round(min(1.0, gdp_per_capita / max_gdp), 4)


def calculate_night_flag(hour_utc: int) -> int:
    """
    Определение флага "ночь" (20:00-6:00).

    Args:
        hour_utc: Час UTC (0-23)

    Returns:
        1 если ночь, 0 если день
    """
    return 1 if (hour_utc >= 20 or hour_utc < 6) else 0


def calculate_season(month: int) -> str:
    """
    Определение сезона по месяцу.

    Args:
        month: Месяц (1-12)

    Returns:
        Название сезона
    """
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"


def get_soil_factor(soil_type: str) -> float:
    """
    Получение коэффициента грунта.

    Args:
        soil_type: Тип грунта

    Returns:
        Коэффициент грунта
    """
    return SOIL_FACTOR.get(soil_type, 0.7)


def calculate_est_mmi(magnitude: float, distance_km: float, soil_type: str) -> float:
    """
    Расчёт оценочной интенсивности MMI по формуле из промпта.

    est_MMI = 1.5 * log10(magnitude) - log10(distance_km + 1) + soil_factor

    Args:
        magnitude: Магнитуда землетрясения
        distance_km: Расстояние до эпицентра (км)
        soil_type: Тип грунта

    Returns:
        Оценочная MMI
    """
    if magnitude <= 0:
        return 0.0

    sf = get_soil_factor(soil_type)
    est_mmi = 1.5 * np.log10(magnitude) - np.log10(distance_km + 1) + sf

    return round(max(0.0, min(12.0, est_mmi)), 2)


def log_transform(value: float) -> float:
    """
    Лог-трансформация для сильно скошенных признаков.

    Args:
        value: Исходное значение

    Returns:
        log(value + 1)
    """
    return float(np.log(value + 1))


def prepare_features(
    earthquake_data: Dict,
    district_data: Dict,
    satellite_features: Optional[Dict] = None,
    social_features: Optional[Dict] = None,
) -> Dict:
    """
    Подготовка полного набора признаков для одного района.

    Args:
        earthquake_data: Данные о землетрясении
            (magnitude, depth, latitude, longitude, datetime)
        district_data: Данные о районе
            (id, name, population, building_count, soil_type, latitude, longitude, city_name)
        satellite_features: Спутниковые признаки (опционально)
        social_features: Признаки соцсетей (опционально)

    Returns:
        Словарь с признаками для модели
    """
    from src.etl.exposure import haversine_distance

    # Извлечение данных
    magnitude = earthquake_data["magnitude"]
    depth = earthquake_data.get("depth", 10.0)
    eq_lat = earthquake_data["latitude"]
    eq_lon = earthquake_data["longitude"]
    eq_datetime = earthquake_data.get("datetime", "")

    district_id = district_data["id"]
    district_name = district_data.get("name", "")
    city_name = district_data.get("city_name", "")
    population = district_data.get("population", 0)
    building_count = district_data.get("building_count", 0)
    soil_type = district_data.get("soil_type", "alluvial")
    dist_lat = district_data.get("latitude", eq_lat)
    dist_lon = district_data.get("longitude", eq_lon)

    # Геопривязка
    distance_km = haversine_distance(eq_lat, eq_lon, dist_lat, dist_lon)

    # Интенсивность
    est_mmi = calculate_est_mmi(magnitude, distance_km, soil_type)
    soil_factor_val = get_soil_factor(soil_type)

    # Время события
    if eq_datetime:
        try:
            dt = datetime.fromisoformat(eq_datetime.replace("Z", "+00:00"))
            hour_utc = dt.hour
            month = dt.month
        except (ValueError, AttributeError):
            hour_utc = 12
            month = 4
    else:
        hour_utc = 12
        month = 4

    night_flag = calculate_night_flag(hour_utc)
    season = calculate_season(month)

    # GDP ratio (из города)
    city_info = CITIES.get(city_name, {})
    gdp_per_capita = city_info.get("gdp_per_capita", 10000.0)
    gdp_ratio = calculate_gdp_ratio(gdp_per_capita)

    # Лог-трансформации
    log_population = log_transform(population)
    log_building_count = log_transform(building_count)

    # Оценка площади (упрощённо)
    estimated_area_km2 = population / 5000.0  # средняя плотность
    population_density = calculate_population_density(population, estimated_area_km2)
    log_population_density = log_transform(population_density)

    # Формирование признаков
    features = {
        "district_id": district_id,
        "magnitude": magnitude,
        "depth": depth,
        "distance_km": round(distance_km, 2),
        "est_mmi": est_mmi,
        "soil_factor": soil_factor_val,
        "population": population,
        "log_population": round(log_population, 4),
        "building_count": building_count,
        "log_building_count": round(log_building_count, 4),
        "population_density": round(population_density, 2),
        "log_population_density": round(log_population_density, 4),
        "gdp_ratio": gdp_ratio,
        "night_flag": night_flag,
        "season_Winter": 1 if season == "Winter" else 0,
        "season_Spring": 1 if season == "Spring" else 0,
        "season_Summer": 1 if season == "Summer" else 0,
        "season_Autumn": 1 if season == "Autumn" else 0,
    }

    # Спутниковые признаки
    if satellite_features:
        features["dndvi"] = satellite_features.get("dndvi", 0.0)
        features["ndvi_before"] = satellite_features.get("ndvi_before", 0.0)
        features["ndvi_after"] = satellite_features.get("ndvi_after", 0.0)
        features["sar_shift"] = satellite_features.get("sar_shift", 0.0)
    else:
        features["dndvi"] = 0.0
        features["ndvi_before"] = 0.0
        features["ndvi_after"] = 0.0
        features["sar_shift"] = 0.0

    # Признаки соцсетей
    if social_features:
        features["tweets_count"] = social_features.get("tweets_count", 0)
        features["tweets_growth_rate"] = social_features.get("tweets_growth_rate", 0.0)
        features["weibo_posts_count"] = social_features.get("weibo_posts_count", 0)
        features["weibo_growth_rate"] = social_features.get("weibo_growth_rate", 0.0)
    else:
        features["tweets_count"] = 0
        features["tweets_growth_rate"] = 0.0
        features["weibo_posts_count"] = 0
        features["weibo_growth_rate"] = 0.0

    return features


def prepare_features_batch(
    earthquake_data: Dict,
    districts_df: pd.DataFrame,
    satellite_features: Optional[Dict] = None,
    social_features: Optional[Dict] = None,
) -> pd.DataFrame:
    """
    Подготовка признаков для всех районов в батче.

    Args:
        earthquake_data: Данные о землетрясении
        districts_df: DataFrame с районами
        satellite_features: Спутниковые признаки
        social_features: Признаки соцсетей

    Returns:
        DataFrame с признаками
    """
    features_list = []

    for idx, row in districts_df.iterrows():
        district_data = row.to_dict()
        features = prepare_features(
            earthquake_data, district_data, satellite_features, social_features
        )
        features_list.append(features)

    return pd.DataFrame(features_list)


def get_feature_names() -> List[str]:
    """
    Получение списка всех названий признаков.

    Returns:
        Список названий признаков
    """
    return [
        "magnitude",
        "depth",
        "distance_km",
        "est_mmi",
        "soil_factor",
        "log_population",
        "log_building_count",
        "log_population_density",
        "gdp_ratio",
        "night_flag",
        "season_Winter",
        "season_Spring",
        "season_Summer",
        "season_Autumn",
        "dndvi",
        "ndvi_before",
        "ndvi_after",
        "sar_shift",
        "tweets_count",
        "tweets_growth_rate",
        "weibo_posts_count",
        "weibo_growth_rate",
    ]
