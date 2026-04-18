"""
GADM loader: загрузка административных границ районов из GeoJSON файла.
Файл: data/districts_geojson.json
Источник: координаты границ районов из открытых данных (GADM-style).
"""
import json
import logging
from typing import Dict, List, Optional
from pathlib import Path

from utils.config import BASE_DIR

logger = logging.getLogger(__name__)


class GADMLoader:
    """Загрузка административных границ районов из GeoJSON."""

    def __init__(self, geojson_path: Optional[Path] = None):
        if geojson_path is None:
            geojson_path = BASE_DIR / "data" / "districts_geojson.json"
        self.geojson_path = geojson_path
        self._data = None
        self._load()

    def _load(self):
        """Загрузка GeoJSON файла."""
        if not self.geojson_path.exists():
            logger.error(f"GeoJSON файл не найден: {self.geojson_path}")
            return
        with open(self.geojson_path, "r", encoding="utf-8") as f:
            self._data = json.load(f)
        logger.info(f"Загружено {len(self._data['features'])} районов из GeoJSON")

    def get_all_districts(self) -> List[Dict]:
        """Получить все районы с границами и метаданными."""
        if not self._data:
            return []
        districts = []
        for feature in self._data["features"]:
            props = feature["properties"]
            geom = feature["geometry"]
            centroid = feature.get("centroid", [0, 0])
            districts.append({
                "district_id": props["district_id"],
                "city_id": props["city_id"],
                "name": props["name"],
                "soil_type": props["soil_type"],
                "centroid_lat": centroid[1],
                "centroid_lon": centroid[0],
                "geometry": geom,
                "area_km2": feature.get("area_km2", 50.0),
                "critical_facilities": feature.get("critical_facilities", 0),
                "source": "gadm_geojson",
            })
        return districts

    def get_district_by_id(self, district_id: int) -> Optional[Dict]:
        """Получить район по ID."""
        for d in self.get_all_districts():
            if d["district_id"] == district_id:
                return d
        return None

    def get_districts_by_city(self, city_id: int) -> List[Dict]:
        """Получить районы города."""
        return [d for d in self.get_all_districts() if d["city_id"] == city_id]
