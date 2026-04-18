"""
ETL Pipeline: извлечение данных из источников, трансформация, загрузка в БД.
"""
import csv
import logging
from pathlib import Path
from typing import List, Dict

from database.database import Database
from data_sources.usgs_client import USGSClient
from data_sources.noaa_client import NOAAClient
from data_sources.osm_loader import OSMLoader
from utils.config import CITIES, BASE_DIR

logger = logging.getLogger(__name__)


class ETLExtract:
    """Извлечение данных из всех источников."""

    def __init__(self):
        self.usgs = USGSClient()
        self.noaa = NOAAClient()
        self.osm = OSMLoader()
        self.db = Database()

    def extract_earthquakes_for_cities(self, years: int = 10, min_mag: float = 4.0) -> List[Dict]:
        """Загрузка землетрясений для всех городов."""
        all_earthquakes = []
        for city_key, city_data in CITIES.items():
            logger.info(f"Загрузка землетрясений для {city_data['city_name']}...")
            eqs = self.usgs.fetch_historical(
                latitude=city_data["latitude"],
                longitude=city_data["longitude"],
                years=years,
                min_magnitude=min_mag,
            )
            all_earthquakes.extend(eqs)
            for eq in eqs:
                try:
                    self.db.save_earthquake(eq)
                except Exception as e:
                    logger.warning(f"Не сохранено {eq.get('event_id', '?')}: {e}")

        logger.info(f"Всего загружено {len(all_earthquakes)} землетрясений")
        return all_earthquakes

    def extract_impacts(self) -> List[Dict]:
        """
        Загрузка impact данных из реального CSV файла + NOAA API fallback.
        Сохраняет в earthquake_impacts таблицу.
        """
        impacts = []

        # 1. Загрузка из реального CSV файла (исторические данные)
        csv_path = BASE_DIR / "data" / "earthquake_impacts.csv"
        if csv_path.exists():
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    impact = {
                        "event_id": row["event_id"],
                        "source": row["source"],
                        "year": int(row["year"]),
                        "month": int(row["month"]),
                        "day": int(row["day"]),
                        "latitude": float(row["latitude"]),
                        "longitude": float(row["longitude"]),
                        "depth_km": float(row["depth_km"]),
                        "magnitude": float(row["magnitude"]),
                        "place": row["place"],
                        "total_deaths": int(row["total_deaths"]),
                        "total_injured": int(row["total_injured"]),
                        "houses_damaged": int(row["houses_damaged"]),
                        "houses_destroyed": int(row.get("houses_destroyed", 0)),
                        "economic_loss_usd": float(row["economic_loss_usd"]),
                        "notes": row.get("notes", ""),
                    }
                    impacts.append(impact)
                    try:
                        self.db.save_impact(impact)
                    except Exception as e:
                        logger.warning(f"Не сохранён impact {impact['event_id']}: {e}")
            logger.info(f"Загружено {len(impacts)} impact записей из CSV")

        # 2. Попытка загрузки из NOAA API (fallback если API недоступен)
        try:
            api_impacts = self.noaa.fetch_significant_earthquakes()
            for impact in api_impacts:
                # Проверяем что такой event_id ещё нет
                existing = [i["event_id"] for i in impacts]
                if impact["event_id"] not in existing:
                    impacts.append(impact)
                    try:
                        self.db.save_impact(impact)
                    except Exception:
                        pass
            logger.info(f"NOAA API: загружено {len(api_impacts)} дополнительных записей")
        except Exception as e:
            logger.info(f"NOAA API недоступен, используем только CSV: {e}")

        logger.info(f"Всего impact записей: {len(impacts)}")
        return impacts

    def extract_osm_buildings(self, districts: List[Dict]) -> Dict:
        """Загрузка данных о зданиях из OSM для районов."""
        results = {}
        for district in districts:
            try:
                osm_data = self.osm.get_buildings_for_district(
                    district.get("centroid_lat", 0),
                    district.get("centroid_lon", 0),
                )
                results[district["district_id"]] = osm_data
            except Exception as e:
                logger.warning(f"OSM ошибка для района {district.get('district_id')}: {e}")
        return results
