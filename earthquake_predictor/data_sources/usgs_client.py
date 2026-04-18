"""
Клиент для загрузки данных о землетрясениях из USGS Earthquake Catalog API.
Реальный источник: https://earthquake.usgs.gov/fdsnws/event/1/
"""
import requests
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional

from utils.config import USGS_API

logger = logging.getLogger(__name__)


class USGSClient:
    """Клиент для USGS Earthquake Catalog API."""

    def __init__(self, api_url: str = USGS_API):
        self.api_url = api_url

    def fetch_earthquakes(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        min_magnitude: float = 2.5,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        max_radius_km: int = 500,
        limit: int = 20000,
    ) -> List[Dict]:
        """
        Загрузка землетрясений из USGS.

        Returns:
            Список словарей с полями: event_id, time_utc, latitude, longitude,
            depth_km, magnitude, place, status
        """
        params = {
            "format": "geojson",
            "minmagnitude": min_magnitude,
            "limit": limit,
            "orderby": "time",
        }
        if start_time:
            params["starttime"] = start_time
        if end_time:
            params["endtime"] = end_time
        if latitude and longitude:
            params["latitude"] = latitude
            params["longitude"] = longitude
            params["maxradiuskm"] = max_radius_km

        try:
            logger.info(f"USGS запрос: {params}")
            resp = requests.get(self.api_url, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()

            earthquakes = []
            for feature in data.get("features", []):
                props = feature["properties"]
                coords = feature["geometry"]["coordinates"]
                event_id = feature.get("id", props.get("code", ""))

                earthquakes.append({
                    "event_id": event_id,
                    "source": "usgs",
                    "time_utc": datetime.fromtimestamp(
                        props["time"] / 1000
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "latitude": coords[1],
                    "longitude": coords[0],
                    "depth_km": coords[2] if len(coords) > 2 else None,
                    "magnitude": props.get("mag", 0),
                    "place": props.get("place", ""),
                    "status": props.get("status", "reviewed"),
                })

            logger.info(f"USGS: загружено {len(earthquakes)} землетрясений")
            return earthquakes

        except Exception as e:
            logger.error(f"USGS ошибка: {e}")
            return []

    def fetch_historical(
        self,
        latitude: float,
        longitude: float,
        years: int = 10,
        min_magnitude: float = 4.0,
    ) -> List[Dict]:
        """Загрузка исторических данных за N лет."""
        end = datetime.utcnow()
        start = end - timedelta(days=years * 365)
        return self.fetch_earthquakes(
            start_time=start.strftime("%Y-%m-%d"),
            end_time=end.strftime("%Y-%m-%d"),
            min_magnitude=min_magnitude,
            latitude=latitude,
            longitude=longitude,
            max_radius_km=800,
            limit=50000,
        )
