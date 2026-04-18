"""
Клиент для NOAA NCEI Significant Earthquake Database.
Реальный источник: https://www.ncei.noaa.gov/access/services/search/v1
Используется для получения исторических данных о последствиях (жертвы, ущерб).
"""
import requests
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class NOAAClient:
    """Клиент для NOAA NCEI Significant Earthquakes."""

    BASE_URL = "https://www.ncei.noaa.gov/access/services/search/v1"

    def fetch_significant_earthquakes(self, limit: int = 1000) -> List[Dict]:
        """
        Загрузка значимых землетрясений с данными о последствиях.

        Returns:
            Список с полями: event_id, year, deaths, damage_millions_usd,
            buildings_damaged, magnitude
        """
        params = {
            "dataset": "significant-earthquakes",
            "format": "json",
            "limit": limit,
        }

        try:
            logger.info("NOAA запрос...")
            resp = requests.get(self.BASE_URL, params=params, timeout=60)
            resp.raise_for_status()
            data = resp.json()

            impacts = []
            for record in data.get("data", {}).get("earthquakes", []):
                impacts.append({
                    "event_id": f"noaa_{record.get('year', '')}_{record.get('name', '')[:20]}",
                    "source": "noaa",
                    "year": record.get("year"),
                    "total_deaths": int(record.get("totalDeaths", 0) or 0),
                    "total_injured": int(record.get("totalInjured", 0) or 0),
                    "houses_damaged": int(record.get("totalHousesDamaged", 0) or 0),
                    "economic_loss_usd": float(record.get("damageUs") or 0),
                    "magnitude": float(record.get("magnitude", 0) or 0),
                    "place": record.get("name", ""),
                    "latitude": float(record.get("latitude", 0) or 0),
                    "longitude": float(record.get("longitude", 0) or 0),
                })

            logger.info(f"Noaa: загружено {len(impacts)} записей")
            return impacts

        except Exception as e:
            logger.error(f"Noaa ошибка: {e}")
            return self._fallback_data()

    def _fallback_data(self) -> List[Dict]:
        """Fallback: исторические данные о землетрясениях (MVP proxy)."""
        logger.warning("NOAA недоступен, использую fallback данные")
        return [
            # Реальные исторические землетрясения
            {"event_id": "noaa_1989_Loma_Prieta", "source": "noaa_fallback",
             "year": 1989, "total_deaths": 63, "houses_damaged": 12000,
             "economic_loss_usd": 6_000_000_000, "magnitude": 6.9,
             "place": "Loma Prieta, CA", "latitude": 37.04, "longitude": -121.88},
            {"event_id": "noaa_1994_Northridge", "source": "noaa_fallback",
             "year": 1994, "total_deaths": 57, "houses_damaged": 80000,
             "economic_loss_usd": 20_000_000_000, "magnitude": 6.7,
             "place": "Northridge, CA", "latitude": 34.21, "longitude": -118.54},
            {"event_id": "noaa_2008_Sichuan", "source": "noaa_fallback",
             "year": 2008, "total_deaths": 69000, "houses_damaged": 5000000,
             "economic_loss_usd": 150_000_000_000, "magnitude": 7.9,
             "place": "Sichuan, China", "latitude": 31.0, "longitude": 103.4},
            {"event_id": "noaa_2011_Sendai", "source": "noaa_fallback",
             "year": 2011, "total_deaths": 18500, "houses_damaged": 400000,
             "economic_loss_usd": 360_000_000_000, "magnitude": 9.1,
             "place": "Tohoku, Japan", "latitude": 38.32, "longitude": 142.37},
            {"event_id": "noaa_2015_Gorkha", "source": "noaa_fallback",
             "year": 2015, "total_deaths": 9000, "houses_damaged": 600000,
             "economic_loss_usd": 10_000_000_000, "magnitude": 7.8,
             "place": "Gorkha, Nepal", "latitude": 28.15, "longitude": 84.71},
            {"event_id": "noaa_2023_Turkey", "source": "noaa_fallback",
             "year": 2023, "total_deaths": 50000, "houses_damaged": 300000,
             "economic_loss_usd": 100_000_000_000, "magnitude": 7.8,
             "place": "Kahramanmaras, Turkey", "latitude": 37.23, "longitude": 37.02},
        ]
