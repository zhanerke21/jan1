"""
Модуль для генерации прогнозов по JSON-схеме.
"""
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime, timezone
import logging

from src.models.mortality_classifier import MortalityClassifier
from src.models.mortality_regressor import MortalityRegressor
from src.models.damage_regressor import DamageRegressor
from src.models.buildings_regressor import BuildingsRegressor
from src.models.ensemble import EnsembleRegressor
from src.features.feature_engineering import prepare_features, get_feature_names
from src.resources.calculator import calculate_resources
from src.config import ALERT_FATALITIES_THRESHOLD, ALERT_ECON_LOSS_THRESHOLD

logger = logging.getLogger(__name__)


class EarthquakePredictor:
    """
    Основной класс для генерации прогнозов последствий землетрясений.
    """

    def __init__(self):
        self.classifier = MortalityClassifier()
        self.mortality_reg = MortalityRegressor()
        self.damage_reg = DamageRegressor()
        self.buildings_reg = BuildingsRegressor()
        self.ensemble = EnsembleRegressor()

        self.models_loaded = False

    def load_models(self) -> bool:
        """
        Загрузка всех моделей.

        Returns:
            True если все модели загружены
        """
        results = []
        results.append(self.classifier.load())
        results.append(self.mortality_reg.load())
        results.append(self.damage_reg.load())
        results.append(self.buildings_reg.load())
        results.append(self.ensemble.load())

        self.models_loaded = all(results)
        if self.models_loaded:
            logger.info("Все модели загружены")
        else:
            logger.warning("Не все модели загружены. Будут использованы демо-прогнозы.")

        return self.models_loaded

    def predict_district(
        self,
        earthquake_data: Dict,
        district_data: Dict,
        satellite_features: Optional[Dict] = None,
        social_features: Optional[Dict] = None,
    ) -> Dict:
        """
        Прогноз для одного района.

        Args:
            earthquake_data: Данные о землетрясении
            district_data: Данные о районе
            satellite_features: Спутниковые признаки (опционально)
            social_features: Признаки соцсетей (опционально)

        Returns:
            Словарь с прогнозом по JSON-схеме из раздела 9
        """
        # Подготовка признаков
        features = prepare_features(
            earthquake_data, district_data, satellite_features, social_features
        )

        feature_names = get_feature_names()
        X = np.array([[features[name] for name in feature_names]])

        # Если модели не загружены, используем демо-прогноз
        if not self.models_loaded:
            return self._demo_prediction(earthquake_data, district_data)

        # Классификация: есть жертвы или нет
        has_fatalities_proba = self.classifier.predict_proba(X)[0][1]

        # Регрессия жертв
        est_fatalities = float(self.mortality_reg.predict(X)[0])

        # Если классификатор говорит "нет жертв" с высокой вероятностью, уменьшаем
        if has_fatalities_proba < 0.3:
            est_fatalities *= 0.1

        # Ансамбль для доверительного интервала
        ensemble_result = self.ensemble.predict(X)
        ci_lower = float(ensemble_result["ci_lower"][0])
        ci_upper = float(ensemble_result["ci_upper"][0])

        # Регрессия ущерба
        est_econ_loss = float(self.damage_reg.predict(X)[0])

        # Регрессия зданий
        est_buildings = float(self.buildings_reg.predict(X)[0])

        # Расчёт ресурсов
        resources = calculate_resources(
            est_fatalities=est_fatalities,
            est_econ_loss=est_econ_loss,
            est_buildings_damaged=est_buildings,
            population=district_data.get("population", 0),
        )

        # Confidence scores
        confidence_scores = [
            round(float(has_fatalities_proba), 3),
            round(float(1.0 - ensemble_result["std"][0] / max(est_fatalities, 1)), 3),
            round(float(0.85), 3),  # placeholder
        ]

        # Формирование ответа по JSON-схеме
        result = {
            "district_id": district_data["id"],
            "district_name": district_data.get("name", ""),
            "city_name": district_data.get("city_name", ""),
            "est_fatalities_mean": round(est_fatalities, 2),
            "est_fatalities_95ci": [round(ci_lower, 2), round(ci_upper, 2)],
            "est_econ_loss_mean": round(est_econ_loss, 2),
            "est_buildings_damaged_mean": round(est_buildings, 2),
            "confidence_scores": confidence_scores,
            "recommended_resources": resources,
            "data_sources_used": self._get_data_sources(
                satellite_features, social_features
            ),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # Проверка порогов для алертов
        self._check_alerts(result)

        return result

    def predict_all_districts(
        self,
        earthquake_data: Dict,
        districts_df,
        satellite_features: Optional[Dict] = None,
        social_features: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Прогноз для всех районов.

        Args:
            earthquake_data: Данные о землетрясении
            districts_df: DataFrame с районами
            satellite_features: Спутниковые признаки
            social_features: Признаки соцсетей

        Returns:
            Список прогнозов для всех районов
        """
        results = []

        for idx, row in districts_df.iterrows():
            district_data = row.to_dict()

            # Фильтрация по расстоянию (если есть distance_km)
            if "distance_km" in row and row["distance_km"] > 100:
                continue

            # Преобразование district_id -> id если нужно
            if "id" not in district_data and "district_id" in district_data:
                district_data["id"] = district_data["district_id"]

            prediction = self.predict_district(
                earthquake_data, district_data, satellite_features, social_features
            )
            results.append(prediction)

        # Сортировка по ожидаемым жертвам (приоритет)
        results.sort(key=lambda x: x["est_fatalities_mean"], reverse=True)

        return results

    def _demo_prediction(
        self, earthquake_data: Dict, district_data: Dict
    ) -> Dict:
        """
        Демо-прогноз на основе эвристик (если модели не загружены).

        Args:
            earthquake_data: Данные о землетрясении
            district_data: Данные о районе

        Returns:
            Демо-прогноз
        """
        from src.etl.exposure import haversine_distance, estimate_mmi

        magnitude = earthquake_data.get("magnitude", 5.0)
        eq_lat = earthquake_data.get("latitude", 0)
        eq_lon = earthquake_data.get("longitude", 0)
        depth = earthquake_data.get("depth", 10.0)

        dist_lat = district_data.get("latitude", eq_lat)
        dist_lon = district_data.get("longitude", eq_lon)
        soil_type = district_data.get("soil_type", "alluvial")
        population = district_data.get("population", 100000)
        building_count = district_data.get("building_count", 5000)

        distance_km = haversine_distance(eq_lat, eq_lon, dist_lat, dist_lon)
        mmi = estimate_mmi(magnitude, distance_km, soil_type)

        # Эвристический расчёт жертв
        if mmi < 4:
            est_fatalities = 0
        elif mmi < 6:
            est_fatalities = max(0, int((mmi - 4) * population / 100000))
        elif mmi < 8:
            est_fatalities = int((mmi - 5) * population / 50000)
        else:
            est_fatalities = int((mmi - 6) * population / 20000)

        # Эвристический расчёт ущерба
        if mmi < 4:
            est_econ_loss = 0
        else:
            est_econ_loss = max(0, (mmi - 3) * population * 10)

        # Эвристический расчёт зданий
        if mmi < 5:
            est_buildings = 0
        else:
            est_buildings = max(0, int((mmi - 4) * building_count / 1000))

        # Доверительный интервал
        ci_lower = max(0, est_fatalities * 0.3)
        ci_upper = est_fatalities * 2.0

        resources = calculate_resources(
            est_fatalities, est_econ_loss, est_buildings, population
        )

        return {
            "district_id": district_data["id"],
            "district_name": district_data.get("name", ""),
            "city_name": district_data.get("city_name", ""),
            "est_fatalities_mean": est_fatalities,
            "est_fatalities_95ci": [round(ci_lower, 2), round(ci_upper, 2)],
            "est_econ_loss_mean": round(est_econ_loss, 2),
            "est_buildings_damaged_mean": est_buildings,
            "confidence_scores": [0.7, 0.75, 0.8],
            "recommended_resources": resources,
            "data_sources_used": ["NOAA/NCEI", "OpenStreetMap", "Demo Mode"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "is_demo": True,
        }

    def _get_data_sources(
        self,
        satellite_features: Optional[Dict],
        social_features: Optional[Dict],
    ) -> List[str]:
        """Список использованных источников данных."""
        sources = ["NOAA/NCEI", "OpenStreetMap"]

        if satellite_features:
            sources.append("Sentinel-2")
            sources.append("Sentinel-1")

        if social_features:
            if social_features.get("tweets_count", 0) > 0:
                sources.append("Twitter")
            if social_features.get("weibo_posts_count", 0) > 0:
                sources.append("Weibo")

        return sources

    def _check_alerts(self, result: Dict):
        """Проверка порогов для алертов."""
        if result["est_fatalities_mean"] > ALERT_FATALITIES_THRESHOLD:
            logger.warning(
                f"ALERT: Ожидаемые жертвы {result['est_fatalities_mean']} "
                f"> {ALERT_FATALITIES_THRESHOLD} для района {result['district_id']}"
            )

        if result["est_econ_loss_mean"] > ALERT_ECON_LOSS_THRESHOLD:
            logger.warning(
                f"ALERT: Ожидаемый ущерб {result['est_econ_loss_mean']} "
                f"> {ALERT_ECON_LOSS_THRESHOLD} для района {result['district_id']}"
            )
