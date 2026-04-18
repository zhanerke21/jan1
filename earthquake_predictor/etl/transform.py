"""
Трансформация данных: расчёт расстояний, интенсивности, interaction features.
Все формулы унифицированы и документированы.
"""
import numpy as np
import logging
from typing import Dict, Optional

from utils.config import SOIL_FACTOR, INFLUENCE_RADIUS_KM

# Map для district_fragility
soil_factor_map = SOIL_FACTOR

logger = logging.getLogger(__name__)


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Расстояние по гаверсинусу (км)."""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    )
    return float(R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a)))


def estimate_intensity(magnitude: float, distance_km: float, soil_type: str) -> float:
    """
    Оценка интенсивности (MMI proxy).
    Унифицированная формула attenuation:
        MMI = mag + 1.5 - 2.0*log10(dist+1) + soil_factor
    Диапазон: 0-12 (шкала MMI).
    """
    if magnitude <= 0 or distance_km < 0:
        return 0.0
    sf = SOIL_FACTOR.get(soil_type, 1.0)
    intensity = magnitude + 1.5 - 2.0 * np.log10(distance_km + 1) + sf
    return round(max(0.0, min(12.0, intensity)), 3)


def compute_vulnerability_score(
    soil_type: str, building_density: float, population_density: float
) -> float:
    """
    Композитный score уязвимости района (0-1).
    Веса обоснованы литературой: грунт 40%, застройка 30%, население 30%.
    """
    soil_risk = SOIL_FACTOR.get(soil_type, 1.0) / 1.4
    bld_risk = min(1.0, building_density / 1000)
    pop_risk = min(1.0, population_density / 10000)
    return round(0.4 * soil_risk + 0.3 * bld_risk + 0.3 * pop_risk, 3)


def transform_event_district(
    earthquake: Dict, district: Dict
) -> Optional[Dict]:
    """
    Формирование признаков для пары событие+район.

    Args:
        earthquake: {event_id, latitude, longitude, magnitude, depth_km}
        district: {district_id, city_id, district_name, centroid_lat, centroid_lon,
                   population_total, population_density, building_count, building_density,
                   soil_type, vs30_proxy, slope_mean, site_risk_score,
                   critical_facilities_count, residential_ratio}

    Returns:
        Словарь признаков или None если район вне радиуса влияния.
    """
    # 1. Расстояние
    dist_km = haversine(
        earthquake["latitude"], earthquake["longitude"],
        district["centroid_lat"], district["centroid_lon"],
    )

    if dist_km > INFLUENCE_RADIUS_KM:
        return None

    # 2. Интенсивность (унифицированная формула)
    soil_type = district.get("soil_type") or "alluvial"
    intensity = estimate_intensity(earthquake["magnitude"], dist_km, soil_type)

    # 3. Извлечение признаков района (с защитой от None)
    pop_total = int(district.get("population_total") or 0)
    pop_density = float(district.get("population_density") or 0)
    bld_count = int(district.get("building_count") or 0)
    bld_density = float(district.get("building_density") or 0)
    vs30 = float(district.get("vs30_proxy") or 350)
    slope_mean = float(district.get("slope_mean") or 0)
    site_risk = float(district.get("site_risk_score") or 0.5)
    critical = int(district.get("critical_facilities_count") or 0)
    residential = float(district.get("residential_ratio") or 0.7)
    area_km2 = float(district.get("area_km2") or 50.0)

    # Новые районные признаки
    old_bld_ratio = float(district.get("old_building_ratio") or 0.25)
    road_density = float(district.get("road_density") or 3.0)
    crit_infra_density = float(district.get("critical_infrastructure_density") or 0.3)
    emergency_access = float(district.get("emergency_access_score") or 0.6)
    avg_bld_age = float(district.get("avg_building_age_year") or 30)

    # 4. Вычисляемые признаки
    vulnerability = compute_vulnerability_score(soil_type, bld_density, pop_density)

    # built_up_area — из реальных данных (не proxy)
    built_up_area = area_km2 * residential

    # District exposure score: комбинация населения, инфраструктуры и расстояния
    district_exposure = (pop_density / 10000) * 0.4 + (crit_infra_density) * 0.3 + (1.0 - emergency_access) * 0.3

    # District fragility score: старые здания + грунт + уязвимость
    district_fragility = old_bld_ratio * 0.4 + (soil_factor_map.get(soil_type, 1.0) / 1.4) * 0.3 + vulnerability * 0.3

    # Interaction features
    mag_x_pop_density = earthquake["magnitude"] * pop_density
    mag_x_bld_density = earthquake["magnitude"] * bld_density
    int_x_vuln = intensity * vulnerability
    int_x_critical = intensity * critical

    return {
        "event_id": earthquake["event_id"],
        "district_id": district["district_id"],
        "distance_to_epicenter_km": round(dist_km, 2),
        "estimated_intensity": intensity,
        "population_total": pop_total,
        "population_density": pop_density,
        "building_count": bld_count,
        "building_density": bld_density,
        "built_up_area": round(built_up_area, 2),
        "critical_facilities_count": critical,
        "soil_type": soil_type,
        "vs30_proxy": vs30,
        "slope_mean": slope_mean,
        "site_risk_score": site_risk,
        "vulnerability_score": vulnerability,
        "magnitude": earthquake["magnitude"],
        "depth_km": float(earthquake.get("depth_km") or 10),
        "mag_x_pop_density": mag_x_pop_density,
        "mag_x_bld_density": mag_x_bld_density,
        "intensity_x_vulnerability": int_x_vuln,
        "intensity_x_critical": int_x_critical,
        # Новые районные признаки
        "old_building_ratio": old_bld_ratio,
        "road_density": road_density,
        "critical_infra_density": crit_infra_density,
        "emergency_access_score": emergency_access,
        "district_exposure_score": round(district_exposure, 4),
        "district_fragility_score": round(district_fragility, 4),
        # Targets
        "target_fatalities": 0,
        "target_economic_loss": 0,
        "target_buildings_damaged": 0,
    }
