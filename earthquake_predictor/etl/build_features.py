"""
Полный ETL pipeline: extract → transform → load → build features.
Использует реальные внешние источники данных.
"""
import logging
from database.database import Database
from database.init_db import init_database
from etl.extract import ETLExtract
from etl.transform import transform_event_district
from etl.load import load_features_to_db

logger = logging.getLogger(__name__)


def run_etl(years: int = 10, min_magnitude: float = 4.0):
    """
    Запуск полного ETL pipeline.
    1. Инициализация БД из внешних файлов
    2. Загрузка землетрясений из USGS
    3. Загрузка impact-данных из CSV + NOAA
    4. Spatial join + формирование признаков
    5. Загрузка в event_district_features
    """
    logger.info("=== ЗАПУСК ETL PIPELINE ===")

    # 1. Инициализация БД из внешних источников
    init_database()

    db = Database()
    extract = ETLExtract()

    # 2. Загрузка землетрясений
    earthquakes = extract.extract_earthquakes_for_cities(years, min_magnitude)
    if not earthquakes:
        logger.warning("USGS не вернул данных, генерирую синтетические")
        earthquakes = _generate_synth_earthquakes()

    # 3. Загрузка impact-данных (сохраняет в БД автоматически)
    impacts = extract.extract_impacts()
    logger.info(f"Impact данных: {len(impacts)}")

    # 4. Получение районов из БД
    districts = db.get_all_districts()
    if not districts:
        logger.error("Нет районов в БД")
        return []

    # 5. Spatial join и трансформация
    all_features = []
    for eq in earthquakes:
        # Сохраняем earthquake в БД (если ещё нет)
        try:
            db.save_earthquake(eq)
        except Exception:
            pass

        for district in districts:
            features = transform_event_district(eq, district)
            if features:
                all_features.append(features)

    logger.info(f"Сформировано {len(all_features)} пар событие×район")

    # 6. Загрузка в БД
    if all_features:
        load_features_to_db(all_features)

    logger.info("=== ETL PIPELINE ЗАВЕРШЁН ===")
    return all_features


def _generate_synth_earthquakes() -> list:
    """Генерация синтетических землетрясений для обучения."""
    import random
    from utils.config import CITIES

    earthquakes = []
    for i in range(500):
        city = random.choice(list(CITIES.values()))
        mag = random.uniform(3.0, 8.5)
        earthquakes.append({
            "event_id": f"synth_{i}",
            "source": "synthetic",
            "time_utc": "2020-01-01 00:00:00",
            "latitude": city["latitude"] + random.uniform(-0.5, 0.5),
            "longitude": city["longitude"] + random.uniform(-0.5, 0.5),
            "depth_km": random.uniform(5, 50),
            "magnitude": round(mag, 1),
            "place": f"Synthetic near {city['city_name']}",
            "status": "reviewed",
        })
    return earthquakes


def build_features_for_prediction(earthquake: dict, districts: list) -> list:
    """
    Формирование признаков для прогнозирования.

    Args:
        earthquake: {event_id, latitude, longitude, magnitude, depth_km}
        districts: список районов из БД

    Returns:
        Список признаков с district_name и city_name
    """
    from utils.config import CITIES

    features_list = []
    for district in districts:
        features = transform_event_district(earthquake, district)
        if features:
            features["district_name"] = district.get("district_name", "")
            city_id = district.get("city_id")
            for ck, cv in CITIES.items():
                if cv["city_id"] == city_id:
                    features["city_name"] = cv["city_name"]
                    break
            features_list.append(features)
    return features_list


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_etl()
