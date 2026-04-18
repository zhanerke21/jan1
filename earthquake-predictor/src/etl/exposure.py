"""
Модуль для расчёта расстояний и интенсивности землетрясений.
"""
import numpy as np
import pandas as pd
from typing import Tuple
import logging

from src.config import SOIL_FACTOR, INFLUENCE_RADIUS_KM

logger = logging.getLogger(__name__)


def haversine_distance(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> float:
    """
    Расчёт расстояния между двумя точками по формуле гаверсинуса.

    Args:
        lat1: Широта точки 1 (градусы)
        lon1: Долгота точки 1 (градусы)
        lat2: Широта точки 2 (градусы)
        lon2: Долгота точки 2 (градусы)

    Returns:
        Расстояние в километрах
    """
    R = 6371.0  # Радиус Земли в км

    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2) ** 2
    )
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    return R * c


def calculate_distances(
    earthquake_lat: float,
    earthquake_lon: float,
    districts_df: pd.DataFrame,
) -> pd.Series:
    """
    Расчёт расстояний от эпицентра до всех районов.

    Args:
        earthquake_lat: Широта эпицентра
        earthquake_lon: Долгота эпицентра
        districts_df: DataFrame с районами (должен содержать latitude, longitude)

    Returns:
        Series с расстояниями в км
    """
    distances = districts_df.apply(
        lambda row: haversine_distance(
            earthquake_lat,
            earthquake_lon,
            row["latitude"],
            row["longitude"],
        ),
        axis=1,
    )
    return distances


def estimate_mmi(magnitude: float, distance_km: float, soil_type: str) -> float:
    """
    Оценка интенсивности MMI по формуле из промпта.

    est_MMI = 1.5 * log10(magnitude) - log10(distance_km + 1) + soil_factor(soil_type)

    Args:
        magnitude: Магнитуда землетрясения
        distance_km: Расстояние до эпицентра (км)
        soil_type: Тип грунта (soft_clay, alluvial, loess, rocky)

    Returns:
        Оценочная интенсивность MMI
    """
    if magnitude <= 0:
        return 0.0

    sf = SOIL_FACTOR.get(soil_type, 0.7)  # default: loess

    # Формула из промпта
    est_mmi = 1.5 * np.log10(magnitude) - np.log10(distance_km + 1) + sf

    # MMI обычно в диапазоне 0-12, но формула может давать большие значения
    # для близких сильных землетрясений, поэтому используем более мягкое ограничение
    est_mmi = max(0.0, est_mmi)

    return round(est_mmi, 2)


def estimate_pga(
    magnitude: float, depth: float, distance_km: float, soil_type: str
) -> float:
    """
    Оценка PGA (Peak Ground Acceleration) по упрощённой формуле.

    est_PGA = exp(a + b*Mw - c*log(depth+1) - d*log(distance_km+1) + f(soil))

    Args:
        magnitude: Магнитуда (Mw)
        depth: Глубина очага (км)
        distance_km: Расстояние до эпицентра (км)
        soil_type: Тип грунта

    Returns:
        PGA в g (ускорение свободного падения)
    """
    # Упрощённые коэффициенты (можно настроить на реальных данных)
    a = -1.5
    b = 0.8
    c = 0.5
    d = 1.2

    sf = SOIL_FACTOR.get(soil_type, 0.7)

    log_pga = (
        a
        + b * magnitude
        - c * np.log(depth + 1)
        - d * np.log(distance_km + 1)
        + sf * 0.3
    )

    pga = np.exp(log_pga)
    return round(max(0.0, pga), 4)


def calculate_exposure(
    earthquake_data: dict,
    districts_df: pd.DataFrame,
    influence_radius_km: float = INFLUENCE_RADIUS_KM,
) -> pd.DataFrame:
    """
    Расчёт exposure (связь событие-район) для всех районов в радиусе влияния.

    Args:
        earthquake_data: Словарь с данными о землетрясении
            (latitude, longitude, magnitude, depth)
        districts_df: DataFrame с районами
        influence_radius_km: Радиус влияния (км)

    Returns:
        DataFrame с exposure данными (earthquake_id, district_id, distance_km, est_intensity)
    """
    eq_lat = earthquake_data["latitude"]
    eq_lon = earthquake_data["longitude"]
    magnitude = earthquake_data["magnitude"]
    depth = earthquake_data.get("depth", 10.0)

    # Расчёт расстояний
    distances = calculate_distances(eq_lat, eq_lon, districts_df)

    # Фильтрация районов в радиусе влияния
    mask = distances <= influence_radius_km
    affected_districts = districts_df[mask].copy()

    if affected_districts.empty:
        logger.warning(
            f"Нет районов в радиусе {influence_radius_km} км от эпицентра"
        )
        return pd.DataFrame()

    # Расчёт интенсивности для каждого района
    results = []
    for idx, row in affected_districts.iterrows():
        dist = distances[idx]
        soil_type = row.get("soil_type", "alluvial")

        mmi = estimate_mmi(magnitude, dist, soil_type)
        pga = estimate_pga(magnitude, depth, dist, soil_type)

        # Используем MMI как est_intensity
        results.append(
            {
                "district_id": row["id"],
                "city_name": row.get("city_name", ""),
                "district_name": row.get("name", ""),
                "distance_km": round(dist, 2),
                "est_mmi": mmi,
                "est_pga": pga,
                "est_intensity": mmi,  # Основная метрика интенсивности
                "soil_type": soil_type,
                "population": row.get("population", 0),
                "building_count": row.get("building_count", 0),
            }
        )

    exposure_df = pd.DataFrame(results)
    logger.info(
        f"Рассчитан exposure для {len(exposure_df)} районов "
        f"(магнитуда: {magnitude}, радиус: {influence_radius_km} км)"
    )

    return exposure_df
