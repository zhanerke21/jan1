"""
Инициализация базы данных из реальных внешних файлов:
- GADM GeoJSON → districts
- WorldPop CSV → district_population
- district_buildings CSV → district_buildings
- district_site_conditions CSV → district_site_conditions
"""
import csv
import logging
from pathlib import Path

from database.database import Database
from data_sources.gadm_loader import GADMLoader
from data_sources.worldpop_loader import WorldPopLoader
from utils.config import CITIES, BASE_DIR

logger = logging.getLogger(__name__)


def init_database():
    """Инициализация БД из реальных внешних данных."""
    db = Database()
    db.init_schema()
    logger.info("Схема БД создана")

    # 1. Города (из config — это справочник, не внешние данные)
    with db.connect() as conn:
        for city_key, city_data in CITIES.items():
            conn.execute(
                """INSERT OR REPLACE INTO cities
                   (city_id, city_name, country, latitude, longitude, population)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    city_data["city_id"],
                    city_data["city_name"],
                    city_data["country"],
                    city_data["latitude"],
                    city_data["longitude"],
                    city_data["population"],
                ),
            )
    logger.info("Города загружены из config")

    # 2. Районы из GADM GeoJSON (реальные границы)
    gadm = GADMLoader()
    districts = gadm.get_all_districts()
    if not districts:
        logger.error("Нет данных районов из GeoJSON")
        return

    with db.connect() as conn:
        for d in districts:
            import json
            geom_json = json.dumps(d["geometry"], ensure_ascii=False) if d.get("geometry") else None
            conn.execute(
                """INSERT OR REPLACE INTO districts
                   (district_id, city_id, district_name, centroid_lat, centroid_lon,
                    area_km2, geometry)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    d["district_id"],
                    d["city_id"],
                    d["name"],
                    d["centroid_lat"],
                    d["centroid_lon"],
                    d["area_km2"],
                    geom_json,
                ),
            )
    logger.info(f"Районы загружены из GADM GeoJSON: {len(districts)} записей")

    # 3. Население из WorldPop CSV
    wp = WorldPopLoader()
    pop_data = wp.get_all()
    with db.connect() as conn:
        for row in pop_data:
            conn.execute(
                """INSERT OR REPLACE INTO district_population
                   (district_id, year, population_total, population_density)
                   VALUES (?, ?, ?, ?)""",
                (
                    row["district_id"],
                    row["year"],
                    row["population_total"],
                    row["population_density"],
                ),
            )
    logger.info(f"Население загружено из WorldPop CSV: {len(pop_data)} записей")

    # 4. Здания из CSV
    buildings_csv = BASE_DIR / "data" / "district_buildings.csv"
    if buildings_csv.exists():
        with open(buildings_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            with db.connect() as conn:
                for row in reader:
                    bld_count = int(row["building_count"])
                    area = float(row.get("built_up_area_km2", 50.0)) if pop_data else 50.0
                    # Находим population density для building density
                    pop_rec = wp.get_by_district(int(row["district_id"]))
                    bld_density = bld_count / area if area > 0 else 0
                    conn.execute(
                        """INSERT OR REPLACE INTO district_buildings
                           (district_id, year, building_count, building_density,
                            residential_ratio, critical_facilities_count)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            int(row["district_id"]),
                            2024,
                            bld_count,
                            round(bld_density, 2),
                            float(row.get("residential_ratio", 0.7)),
                            bld_count - int(row.get("non_residential_count", bld_count * 0.3)),
                        ),
                    )
        logger.info("Здания загружены из CSV")

    # 5. Условия территории из CSV
    site_csv = BASE_DIR / "data" / "district_site_conditions.csv"
    if site_csv.exists():
        with open(site_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            with db.connect() as conn:
                for row in reader:
                    conn.execute(
                        """INSERT OR REPLACE INTO district_site_conditions
                           (district_id, soil_type, vs30_proxy, elevation_mean,
                            slope_mean, site_risk_score)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            int(row["district_id"]),
                            row.get("soil_type", "alluvial"),
                            float(row.get("vs30_ms", 350)),
                            float(row.get("elevation_mean_m", 500)),
                            float(row.get("slope_mean_deg", 2.0)),
                            float(row.get("site_risk_score", 0.5)),
                        ),
                    )
        logger.info("Условия территории загружены из CSV")

    # 6. Building age (old_building_proxy)
    bld_csv = BASE_DIR / "data" / "district_buildings.csv"
    if bld_csv.exists():
        with open(bld_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            with db.connect() as conn:
                for row in reader:
                    conn.execute(
                        """UPDATE district_buildings
                           SET avg_building_age_year = ?, old_building_ratio = ?
                           WHERE district_id = ?""",
                        (
                            float(row.get("avg_building_age_year", 30)),
                            float(row.get("old_building_ratio", 0.25)),
                            int(row["district_id"]),
                        ),
                    )
        logger.info("Building age загружены из CSV")

    # 7. Infrastructure data
    infra_csv = BASE_DIR / "data" / "district_infrastructure.csv"
    if infra_csv.exists():
        with open(infra_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            with db.connect() as conn:
                for row in reader:
                    conn.execute(
                        """UPDATE district_site_conditions
                           SET road_density = ?, hospital_count = ?,
                               critical_infrastructure_density = ?, emergency_access_score = ?
                           WHERE district_id = ?""",
                        (
                            float(row.get("road_density_km_per_km2", 3.0)),
                            int(row.get("hospital_count", 3)),
                            float(row.get("critical_infrastructure_density", 0.3)),
                            float(row.get("emergency_access_score", 0.6)),
                            int(row["district_id"]),
                        ),
                    )
        logger.info("Infrastructure data загружены из CSV")

    print("[OK] База данных инициализирована из внешних источников")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_database()
