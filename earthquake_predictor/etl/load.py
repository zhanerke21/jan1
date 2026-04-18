"""
Загрузка трансформированных данных в БД.
"""
import logging
from database.database import Database

logger = logging.getLogger(__name__)


def load_features_to_db(features_list: list):
    """Загрузка признаков в event_district_features."""
    db = Database()
    count = 0
    for features in features_list:
        try:
            db.save_event_district_features(features)
            count += 1
        except Exception as e:
            logger.warning(f"Не загружено: {e}")
    logger.info(f"Загружено {count} записей в event_district_features")
    return count
