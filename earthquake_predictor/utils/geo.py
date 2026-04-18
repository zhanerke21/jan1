"""
Гео-утилиты: haversine, intensity, bounding box.
"""
import numpy as np
from typing import Tuple


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Расстояние между точками (км)."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)
    return float(R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def bbox_from_point(lat: float, lon: float, radius_km: float) -> Tuple[float, float, float, float]:
    """Bounding box из точки и радиуса."""
    delta = radius_km / 111.0
    return lat - delta, lon - delta, lat + delta, lon + delta


def estimate_mmi(magnitude: float, distance_km: float, soil_factor: float = 1.0) -> float:
    """Оценка MMI."""
    if magnitude <= 0:
        return 0.0
    return max(0.0, 1.5 * np.log10(magnitude) - np.log10(distance_km + 1) + soil_factor)
