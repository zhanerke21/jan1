"""
Модуль подключения к базе данных (SQLite для MVP, архитектура готова для PostgreSQL).
"""
import sqlite3
import logging
from pathlib import Path
from typing import Optional
from contextlib import contextmanager

from utils.config import DB_PATH

logger = logging.getLogger(__name__)


class Database:
    """Управление подключением к SQLite базе данных."""

    _instance: Optional["Database"] = None

    def __new__(cls, db_path: Optional[Path] = None):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, db_path: Optional[Path] = None):
        if self._initialized:
            return
        self.db_path = db_path or DB_PATH
        self._initialized = True
        logger.info(f"Database инициализирован: {self.db_path}")

    @contextmanager
    def connect(self):
        """Контекстный менеджер для подключения к БД."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Ошибка БД: {e}")
            raise
        finally:
            conn.close()

    def execute(self, query: str, params: tuple = ()):
        """Выполнение запроса с возвратом результата."""
        with self.connect() as conn:
            cursor = conn.execute(query, params)
            return cursor.fetchall()

    def execute_one(self, query: str, params: tuple = ()):
        """Выполнение запроса с возвратом одной строки."""
        with self.connect() as conn:
            cursor = conn.execute(query, params)
            return cursor.fetchone()

    def executemany(self, query: str, params_list: list):
        """Выполнение массового запроса."""
        with self.connect() as conn:
            conn.executemany(query, params_list)

    def init_schema(self, schema_file: Optional[str] = None):
        """Инициализация схемы БД из SQL файла."""
        if schema_file is None:
            schema_file = str(Path(__file__).parent / "schema.sql")

        with open(schema_file, "r", encoding="utf-8") as f:
            schema_sql = f.read()

        with self.connect() as conn:
            conn.executescript(schema_sql)

        logger.info("Схема БД инициализирована")

    def get_districts_by_city(self, city_id: int) -> list:
        """Получить все районы города."""
        query = """
            SELECT d.district_id, d.city_id, d.district_name, d.centroid_lat, d.centroid_lon,
                   dp.population_total, dp.population_density,
                   db.building_count, db.building_density, db.residential_ratio, db.critical_facilities_count,
                   dsc.soil_type, dsc.vs30_proxy, dsc.elevation_mean, dsc.slope_mean, dsc.site_risk_score
            FROM districts d
            LEFT JOIN district_population dp ON d.district_id = dp.district_id
            LEFT JOIN district_buildings db ON d.district_id = db.district_id
            LEFT JOIN district_site_conditions dsc ON d.district_id = dsc.district_id
            WHERE d.city_id = ?
        """
        return [dict(row) for row in self.execute(query, (city_id,))]

    def get_all_districts(self) -> list:
        """Получить все районы."""
        query = """
            SELECT d.district_id, d.city_id, d.district_name, d.centroid_lat, d.centroid_lon,
                   dp.population_total, dp.population_density,
                   db.building_count, db.building_density, db.residential_ratio, db.critical_facilities_count,
                   dsc.soil_type, dsc.vs30_proxy, dsc.elevation_mean, dsc.slope_mean, dsc.site_risk_score
            FROM districts d
            LEFT JOIN district_population dp ON d.district_id = dp.district_id
            LEFT JOIN district_buildings db ON d.district_id = db.district_id
            LEFT JOIN district_site_conditions dsc ON d.district_id = dsc.district_id
        """
        return [dict(row) for row in self.execute(query)]

    def save_earthquake(self, event: dict):
        """Сохранить землетрясение."""
        query = """
            INSERT OR REPLACE INTO earthquakes
            (event_id, source, time_utc, latitude, longitude, depth_km, magnitude, place, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        try:
            self.execute_one(
                query,
                (
                    event["event_id"],
                    event.get("source", "usgs"),
                    event.get("time_utc", "2020-01-01 00:00:00"),
                    event["latitude"],
                    event["longitude"],
                    event.get("depth_km", 10),
                    event["magnitude"],
                    event.get("place", ""),
                    event.get("status", "reviewed"),
                ),
            )
        except Exception as e:
            logger.debug(f"Не сохранено землетрясение {event.get('event_id', '?')}: {e}")

    def save_event_district_features(self, features: dict):
        """Сохранить признаки событие+район."""
        query = """
            INSERT OR REPLACE INTO event_district_features
            (event_id, district_id, distance_to_epicenter_km, estimated_intensity,
             population_total, population_density, building_count, building_density,
             soil_type, vs30_proxy, slope_mean, site_risk_score, vulnerability_score,
             magnitude, depth_km,
             mag_x_pop_density, mag_x_bld_density,
             intensity_x_vulnerability, intensity_x_critical,
             target_fatalities, target_economic_loss, target_buildings_damaged)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        self.execute_one(
            query,
            (
                features["event_id"],
                features["district_id"],
                features["distance_to_epicenter_km"],
                features["estimated_intensity"],
                features.get("population_total", 0),
                features.get("population_density", 0),
                features.get("building_count", 0),
                features.get("building_density", 0),
                features.get("soil_type", ""),
                features.get("vs30_proxy", 0),
                features.get("slope_mean", 0),
                features.get("site_risk_score", 0),
                features.get("vulnerability_score", 0.5),
                features.get("magnitude", 0),
                features.get("depth_km", 10),
                features.get("mag_x_pop_density", 0),
                features.get("mag_x_bld_density", 0),
                features.get("intensity_x_vulnerability", 0),
                features.get("intensity_x_critical", 0),
                features.get("target_fatalities", 0),
                features.get("target_economic_loss", 0),
                features.get("target_buildings_damaged", 0),
            ),
        )

    def save_impact(self, impact: dict):
        """Сохранить impact-данные землетрясения."""
        # Сначала сохраняем earthquake если его нет
        eq_query = "SELECT COUNT(*) FROM earthquakes WHERE event_id = ?"
        result = self.execute_one(eq_query, (impact.get("event_id", ""),))
        if result and result[0] == 0:
            self.execute_one(
                """INSERT OR REPLACE INTO earthquakes
                   (event_id, source, time_utc, latitude, longitude, magnitude, place)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    impact.get("event_id", ""),
                    impact.get("source", "noaa"),
                    f"{impact.get('year', 2000)}-01-01 00:00:00",
                    impact.get("latitude", 0),
                    impact.get("longitude", 0),
                    impact.get("magnitude", 0),
                    impact.get("place", ""),
                ),
            )

        query = """
            INSERT OR REPLACE INTO earthquake_impacts
            (event_id, source, total_deaths, total_injured,
             houses_damaged, houses_destroyed, economic_loss_usd, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        self.execute_one(
            query,
            (
                impact.get("event_id", ""),
                impact.get("source", "noaa"),
                impact.get("total_deaths", 0),
                impact.get("total_injured", 0),
                impact.get("houses_damaged", 0),
                impact.get("houses_destroyed", 0),
                impact.get("economic_loss_usd", 0),
                impact.get("notes", ""),
            ),
        )

    def save_model_metric(self, model_name: str, metric_type: str,
                          metric_name: str, metric_value: float,
                          train_or_test: str = "test"):
        """Сохранить метрику модели в БД."""
        if metric_value is None or (isinstance(metric_value, float) and (metric_value != metric_value)):
            return  # skip NaN/None
        query = """
            INSERT INTO model_metrics
            (model_name, metric_type, metric_name, metric_value, train_or_test)
            VALUES (?, ?, ?, ?, ?)
        """
        try:
            self.execute_one(
                query,
                (model_name, metric_type, metric_name, float(metric_value), train_or_test),
            )
        except Exception as e:
            logger.debug(f"Не сохранена метрика {model_name}/{metric_name}: {e}")
