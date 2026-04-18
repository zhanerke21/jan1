"""
Модуль для загрузки данных о городах и районах.
"""
import pandas as pd
from typing import Dict, List, Optional
import logging

from src.config import CITIES, DISTRICTS

logger = logging.getLogger(__name__)


class CityLoader:
    """Загрузка и управление данными о городах."""

    def __init__(self):
        self.cities_df = self._load_cities()

    def _load_cities(self) -> pd.DataFrame:
        """Загрузка данных о городах из конфигурации."""
        records = []
        for city_id, city_data in enumerate(CITIES.keys(), start=1):
            info = CITIES[city_data]
            records.append(
                {
                    "id": city_id,
                    "name": city_data,
                    "country": info["country"],
                    "latitude": info["latitude"],
                    "longitude": info["longitude"],
                    "population": info["population"],
                    "gdp_per_capita": info["gdp_per_capita"],
                }
            )
        df = pd.DataFrame(records)
        logger.info(f"Загружено {len(df)} городов")
        return df

    def get_city_by_name(self, name: str) -> Optional[Dict]:
        """Получить данные города по названию."""
        if name in CITIES:
            return CITIES[name]
        return None

    def get_all_cities(self) -> pd.DataFrame:
        """Вернуть все города как DataFrame."""
        return self.cities_df.copy()

    def get_city_by_id(self, city_id: int) -> Optional[Dict]:
        """Получить данные города по ID."""
        for idx, row in self.cities_df.iterrows():
            if row["id"] == city_id:
                return row.to_dict()
        return None


class DistrictLoader:
    """Загрузка и управление данными о районах."""

    def __init__(self):
        self.districts_df = self._load_districts()

    def _load_districts(self) -> pd.DataFrame:
        """Загрузка данных о районах из конфигурации."""
        records = []
        for district_id, district_data in DISTRICTS.items():
            city_name = district_data["city"]
            # Находим city_id и координаты города
            city_id = None
            city_lat = None
            city_lon = None
            for idx, city_name_key in enumerate(CITIES.keys(), start=1):
                if city_name_key == city_name:
                    city_id = idx
                    city_lat = CITIES[city_name_key]["latitude"]
                    city_lon = CITIES[city_name_key]["longitude"]
                    break

            # Добавляем небольшие смещения для координат районов
            # (реальные районы имеют разные координаты)
            import hashlib
            h = hashlib.md5(f"{city_name}_{district_data['name']}".encode()).hexdigest()
            lat_offset = (int(h[:8], 16) % 100 - 50) / 1000.0  # ±0.05 градуса
            lon_offset = (int(h[8:16], 16) % 100 - 50) / 1000.0

            records.append(
                {
                    "id": district_id,
                    "city_id": city_id,
                    "city_name": city_name,
                    "name": district_data["name"],
                    "population": district_data["population"],
                    "building_count": district_data["building_count"],
                    "soil_type": district_data["soil_type"],
                    "latitude": round(city_lat + lat_offset, 4),
                    "longitude": round(city_lon + lon_offset, 4),
                }
            )
        df = pd.DataFrame(records)
        logger.info(f"Загружено {len(df)} районов")
        return df

    def get_districts_by_city(self, city_name: str) -> pd.DataFrame:
        """Получить все районы города."""
        return self.districts_df[
            self.districts_df["city_name"] == city_name
        ].copy()

    def get_district_by_id(self, district_id: int) -> Optional[Dict]:
        """Получить район по ID."""
        district = self.districts_df[
            self.districts_df["id"] == district_id
        ]
        if not district.empty:
            return district.iloc[0].to_dict()
        return None

    def get_all_districts(self) -> pd.DataFrame:
        """Вернуть все районы как DataFrame."""
        return self.districts_df.copy()

    def get_districts_for_cities(self, city_names: List[str]) -> pd.DataFrame:
        """Получить районы для списка городов."""
        return self.districts_df[
            self.districts_df["city_name"].isin(city_names)
        ].copy()
