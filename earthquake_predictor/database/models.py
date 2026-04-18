"""
SQLAlchemy модели базы данных.
"""
from datetime import datetime
from typing import Optional


# Модели для справки (основная работа через database.py)
# При переходе на PostgreSQL использовать эти модели

class City:
    """Город."""
    city_id: int
    city_name: str
    country: str
    latitude: float
    longitude: float
    population: int


class District:
    """Район."""
    district_id: int
    city_id: int
    district_name: str
    area_km2: Optional[float]
    centroid_lat: float
    centroid_lon: float
    geometry: Optional[str]  # GeoJSON


class Earthquake:
    """Землетрясение."""
    event_id: str
    source: str
    time_utc: datetime
    latitude: float
    longitude: float
    depth_km: Optional[float]
    magnitude: float
    place: Optional[str]
    status: str


class EarthquakeImpact:
    """Воздействие землетрясения."""
    impact_id: int
    event_id: str
    source: str
    total_deaths: int
    total_injured: int
    houses_damaged: int
    houses_destroyed: int
    economic_loss_usd: float
    notes: Optional[str]


class EventDistrictFeature:
    """Признаки событие×район."""
    row_id: int
    event_id: str
    district_id: int
    distance_to_epicenter_km: float
    estimated_intensity: float
    population_total: int
    population_density: float
    building_count: int
    building_density: float
    soil_type: str
    vs30_proxy: float
    vulnerability_score: float
    magnitude: float
    depth_km: float
    mag_x_pop_density: float
    mag_x_bld_density: float
    intensity_x_vulnerability: float
    intensity_x_critical: float
    target_fatalities: float
    target_economic_loss: float
    target_buildings_damaged: float
