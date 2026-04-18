"""
Модуль для загрузки данных о землетрясениях из USGS API.
"""
import requests
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
import logging

from src.config import USGS_API_URL

logger = logging.getLogger(__name__)


class EarthquakeLoader:
    """Загрузка данных о землетрясениях из USGS Earthquake Hazards Program API."""

    def __init__(self, api_url: str = USGS_API_URL):
        self.api_url = api_url

    def fetch_earthquakes(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        min_magnitude: float = 2.5,
        max_magnitude: float = 10.0,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        max_radius_km: int = 500,
        limit: int = 20000,
    ) -> pd.DataFrame:
        """
        Загрузка данных о землетрясениях из USGS API.

        Args:
            start_time: Начало периода (ISO 8601 format)
            end_time: Конец периода (ISO 8601 format)
            min_magnitude: Минимальная магнитуда
            max_magnitude: Максимальная магнитуда
            latitude: Широта центра области поиска
            longitude: Долгота центра области поиска
            max_radius_km: Радиус поиска (км)
            limit: Максимальное количество записей

        Returns:
            DataFrame с данными о землетрясениях
        """
        params = {
            "format": "geojson",
            "minmagnitude": min_magnitude,
            "maxmagnitude": max_magnitude,
            "limit": limit,
            "orderby": "time",
        }

        if start_time:
            params["starttime"] = start_time
        if end_time:
            params["endtime"] = end_time
        if latitude is not None and longitude is not None:
            params["latitude"] = latitude
            params["longitude"] = longitude
            params["maxradiuskm"] = max_radius_km

        try:
            logger.info(f"Запрос данных о землетрясениях: {params}")
            response = requests.get(self.api_url, params=params, timeout=60)
            response.raise_for_status()

            data = response.json()
            earthquakes = self._parse_geojson(data)
            logger.info(f"Загружено {len(earthquakes)} землетрясений")
            return earthquakes

        except requests.RequestException as e:
            logger.error(f"Ошибка при запросе данных о землетрясениях: {e}")
            raise

    def _parse_geojson(self, geojson_data: dict) -> pd.DataFrame:
        """Парсинг GeoJSON ответа USGS в DataFrame."""
        records = []
        for feature in geojson_data.get("features", []):
            props = feature.get("properties", {})
            geometry = feature.get("geometry", {})
            coords = geometry.get("coordinates", [None, None, None])

            record = {
                "id": feature.get("id", props.get("code", "")),
                "datetime": datetime.fromtimestamp(
                    props.get("time", 0) / 1000
                ).isoformat()
                + "Z",
                "latitude": coords[1],
                "longitude": coords[0],
                "magnitude": props.get("mag", 0.0),
                "depth": coords[2] if len(coords) > 2 else 0.0,
                "mag_type": props.get("magType", ""),
                "place": props.get("place", ""),
                "felt": props.get("felt", 0),
                "tsunami": props.get("tsunami", 0),
            }
            records.append(record)

        df = pd.DataFrame(records)
        if not df.empty:
            # Добавляем расчётные поля
            df["pga50yr"] = 0.0  # Заглушка, можно рассчитать из моделей опасности
            df["mmi_max"] = df["magnitude"].apply(self._estimate_mmi)

        return df

    @staticmethod
    def _estimate_mmi(magnitude: float) -> float:
        """
        Оценка максимальной MMI по магнитуде (упрощённая формула).
        Для эпицентра: MMI ≈ 1.5 * log10(M) + 3.0
        """
        if magnitude <= 0:
            return 0.0
        return round(1.5 * (magnitude ** 0.5) + 3.0, 2)

    def fetch_historical_data(
        self,
        years: int = 10,
        min_magnitude: float = 4.0,
    ) -> pd.DataFrame:
        """
        Загрузка исторических данных за последние N лет.

        Args:
            years: Количество лет истории
            min_magnitude: Минимальная магнитуда

        Returns:
            DataFrame с историческими данными
        """
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(days=years * 365)

        return self.fetch_earthquakes(
            start_time=start_time.strftime("%Y-%m-%d"),
            end_time=end_time.strftime("%Y-%m-%d"),
            min_magnitude=min_magnitude,
            limit=50000,
        )

    def fetch_earthquakes_for_region(
        self,
        region_name: str,
        years: int = 10,
        min_magnitude: float = 4.0,
    ) -> pd.DataFrame:
        """
        Загрузка данных о землетрясениях для конкретного региона.

        Args:
            region_name: Название региона (Almaty, Chengdu, Xian)
            years: Количество лет истории
            min_magnitude: Минимальная магнитуда

        Returns:
            DataFrame с данными о землетрясениях
        """
        from src.config import CITIES

        if region_name not in CITIES:
            raise ValueError(f"Регион {region_name} не найден в конфигурации")

        city = CITIES[region_name]
        return self.fetch_earthquakes(
            latitude=city["latitude"],
            longitude=city["longitude"],
            max_radius_km=500,
            min_magnitude=min_magnitude,
            start_time=(datetime.utcnow() - timedelta(days=years * 365)).strftime(
                "%Y-%m-%d"
            ),
            end_time=datetime.utcnow().strftime("%Y-%m-%d"),
            limit=20000,
        )
