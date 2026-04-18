"""
WorldPop loader: загрузка населения и плотности из CSV файла.
Файл: data/district_population.csv
Источник: реалистичные данные на основе WorldPop (2024).
"""
import csv
import logging
from typing import Dict, List, Optional
from pathlib import Path

from utils.config import BASE_DIR

logger = logging.getLogger(__name__)


class WorldPopLoader:
    """Загрузка данных о населении из CSV (WorldPop-style)."""

    def __init__(self, csv_path: Optional[Path] = None):
        if csv_path is None:
            csv_path = BASE_DIR / "data" / "district_population.csv"
        self.csv_path = csv_path
        self._data: List[Dict] = []
        self._load()

    def _load(self):
        """Загрузка CSV файла."""
        if not self.csv_path.exists():
            logger.error(f"CSV файл не найден: {self.csv_path}")
            return
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self._data.append({
                    "district_id": int(row["district_id"]),
                    "district_name": row["district_name"],
                    "city_id": int(row["city_id"]),
                    "year": int(row["year"]),
                    "population_total": int(row["population_total"]),
                    "population_density": float(row["population_density"]),
                    "built_up_area_km2": float(row["built_up_area_km2"]),
                    "residential_ratio": float(row["residential_ratio"]),
                })
        logger.info(f"Загружено {len(self._data)} записей населения из CSV")

    def get_all(self) -> List[Dict]:
        """Получить все записи."""
        return list(self._data)

    def get_by_district(self, district_id: int) -> Optional[Dict]:
        """Получить данные района по ID."""
        for row in self._data:
            if row["district_id"] == district_id:
                return row
        return None

    def get_by_city(self, city_id: int) -> List[Dict]:
        """Получить данные всех районов города."""
        return [r for r in self._data if r["city_id"] == city_id]
