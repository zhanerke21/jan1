"""
Клиент для загрузки данных о зданиях из OpenStreetMap через Overpass API.
Реальный источник: https://overpass-api.de/api/interpreter
"""
import requests
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class OSMLoader:
    """Загрузка данных о зданиях из OpenStreetMap."""

    OVERPASS_URL = "https://overpass-api.de/api/interpreter"

    def get_buildings_in_bbox(
        self, min_lat: float, min_lon: float, max_lat: float, max_lon: float
    ) -> Dict:
        """
        Загрузка зданий в bounding box.

        Returns:
            Словарь с building_count, built_up_area proxy
        """
        query = f"""
        [out:json][timeout:60];
        (
          way["building"]({min_lat},{min_lon},{max_lat},{max_lon});
        );
        out count;
        """
        try:
            resp = requests.post(
                self.OVERPASS_URL,
                data={"data": query},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            building_count = data.get("elements", [{}])[0].get("count", 0) if data.get("elements") else 0
            return {"building_count": building_count, "source": "osm"}
        except Exception as e:
            logger.warning(f"OSM недоступен: {e}")
            return {"building_count": 0, "source": "proxy"}

    def get_buildings_for_district(self, lat: float, lon: float, radius_km: float = 5.0) -> Dict:
        """Загрузка зданий для района."""
        delta = radius_km / 111.0  # примерно градусы
        return self.get_buildings_in_bbox(
            lat - delta, lon - delta, lat + delta, lon + delta
        )
