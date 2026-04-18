"""
Инференс: генерация прогнозов через реальные обученные модели.
Включает SHAP explainability, ensemble uncertainty, ranking.
"""
import numpy as np
import logging
from typing import Dict, List, Optional
from datetime import datetime, timezone

from ml.train_models import EarthquakeMLModels
from ml.preprocessing import FEATURE_COLUMNS, PreprocessingPipeline

logger = logging.getLogger(__name__)


class InferenceEngine:
    """Генерация прогнозов через реальные ML модели."""

    def __init__(self):
        self.models = EarthquakeMLModels()
        self.preprocessor = PreprocessingPipeline()
        self.models_loaded = False
        self.shap_explainer = None
        self._shap_importance_cache = {}

    def load_models(self) -> bool:
        """Загрузка моделей + preprocessor + инициализация SHAP."""
        self.models_loaded = self.models.load_models()
        # Загружаем preprocessor
        self.preprocessor.load()
        if self.models_loaded:
            # Инициализация SHAP
            try:
                import shap
                if self.models.fatalities_regressor:
                    self.shap_explainer = shap.TreeExplainer(self.models.fatalities_regressor)
                    logger.info("SHAP explainer инициализирован")
            except ImportError:
                logger.info("SHAP не установлен, объяснения через feature importance")
            except Exception as e:
                logger.warning(f"SHAP ошибка: {e}")
        return self.models_loaded

    def fit_preprocessor(self, X_train: np.ndarray):
        """Обучение preprocessing pipeline на train данных."""
        # Создаём dummy DataFrame для fit
        import pandas as pd
        dummy_df = pd.DataFrame(X_train, columns=FEATURE_COLUMNS)
        self.preprocessor.fit_transform(dummy_df)

    def predict(
        self,
        features_list: List[Dict],
        use_ensemble: bool = True,
    ) -> List[Dict]:
        """
        Прогноз последствий для всех районов через ML модели.
        """
        if not self.models_loaded:
            logger.warning("Модели не загружены, использую heuristic fallback")
            return self._heuristic_predict(features_list)

        import pandas as pd
        df = pd.DataFrame(features_list)

        # Проверка что все колонки есть
        for col in FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = 0

        # Preprocessing
        try:
            X = self.preprocessor.transform(df)
        except RuntimeError:
            # Preprocessor не обучен — используем raw features с fillna median
            X = df[FEATURE_COLUMNS].fillna(df[FEATURE_COLUMNS].median()).values.astype(np.float32)
            logger.warning("Preprocessor не обучен, используем raw features с median fill")
        except Exception:
            X = df[FEATURE_COLUMNS].fillna(0).values.astype(np.float32)

        predictions = []
        for i, features in enumerate(features_list):
            x_i = X[i:i+1]

            # 1. Классификация: есть жертвы или нет
            has_fatalities_proba = 1.0
            if self.models.fatalities_classifier:
                proba = self.models.fatalities_classifier.predict_proba(x_i)[0]
                if len(proba) > 1:
                    has_fatalities_proba = float(proba[1])
                else:
                    has_fatalities_proba = float(proba[0])

            # 2. Регрессор жертв
            fatalities = 0.0
            if self.models.fatalities_regressor and has_fatalities_proba > 0.3:
                fatalities = float(self.models.fatalities_regressor.predict(x_i)[0])
                fatalities = max(0, fatalities)

            # 3. Регрессор ущерба
            econ_loss = 0.0
            if self.models.economic_loss_regressor:
                log_pred = self.models.economic_loss_regressor.predict(x_i)[0]
                econ_loss = float(np.expm1(log_pred))
                econ_loss = max(0, econ_loss)

            # 4. Регрессор зданий
            buildings = 0.0
            if self.models.buildings_regressor:
                buildings = float(self.models.buildings_regressor.predict(x_i)[0])
                buildings = max(0, buildings)

            # 5. Uncertainty estimation — ensemble variance через bootstrap
            ci_lower, ci_upper, uncertainty_method = self._estimate_uncertainty(
                x_i, fatalities, features
            )

            # 6. SHAP объяснение
            explanation = self._explain(features, x_i, fatalities, econ_loss)

            # 7. Ресурсы
            resources = self._calculate_resources(fatalities, econ_loss, buildings)

            # 8. Confidence score (из classifier + uncertainty)
            ci_width = ci_upper - ci_lower if ci_upper > ci_lower else 1
            confidence = max(0.3, min(0.95, has_fatalities_proba * (1.0 - ci_width / max(fatalities * 2, 1))))

            predictions.append({
                "district_id": features["district_id"],
                "district_name": features.get("district_name", ""),
                "city_name": features.get("city_name", ""),
                "est_fatalities": round(fatalities, 2),
                "est_fatalities_95ci": [round(ci_lower, 2), round(ci_upper, 2)],
                "est_economic_loss": round(econ_loss, 2),
                "est_buildings_damaged": round(buildings, 2),
                "confidence_score": round(confidence, 3),
                "risk_level": self._get_risk_level(fatalities),
                "recommended_resources": resources,
                "explanation": explanation,
                "data_sources_used": self._get_data_sources(),
                "uncertainty_method": uncertainty_method,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

        # Сортировка по жертвам
        predictions.sort(key=lambda x: x["est_fatalities"], reverse=True)
        return predictions

    def _estimate_uncertainty(self, x_i: np.ndarray, mean_pred: float, features: Dict) -> tuple:
        """
        Оценка неопределённости через bootstrap-вариацию.

        Returns:
            (ci_lower, ci_upper, method)
        """
        if not self.models.fatalities_regressor:
            return max(0, mean_pred * 0.3), mean_pred * 2.0, "heuristic_range"

        try:
            # Bootstrap через noise injection (10 итераций)
            preds = []
            for seed_offset in range(10):
                np.random.seed(42 + seed_offset)
                noise = np.random.normal(0, 0.02, x_i.shape)
                noisy_x = x_i + noise
                p = self.models.fatalities_regressor.predict(noisy_x)[0]
                preds.append(max(0, p))

            std = float(np.std(preds))
            ci_lower = max(0, mean_pred - 1.96 * std)
            ci_upper = mean_pred + 1.96 * std

            # Если std очень маленькая — используем heuristic fallback
            if std < mean_pred * 0.01 and mean_pred > 0:
                ci_lower = max(0, mean_pred * 0.5)
                ci_upper = mean_pred * 2.0
                return ci_lower, ci_upper, "heuristic_fallback"

            return ci_lower, ci_upper, "bootstrap_variance"

        except Exception:
            return max(0, mean_pred * 0.3), mean_pred * 2.0, "heuristic_range"

    def _explain(self, features: Dict, x_i: np.ndarray, fatalities: float, econ_loss: float) -> str:
        """
        Объяснение прогноза с feature importance.
        """
        if self.shap_explainer is not None:
            try:
                shap_values = self.shap_explainer.shap_values(x_i)
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]

                abs_shap = np.abs(shap_values[0])
                top_idx = np.argsort(abs_shap)[::-1][:3]

                parts = []
                for idx in top_idx:
                    direction = "+" if shap_values[0][idx] > 0 else ""
                    parts.append(f"{FEATURE_COLUMNS[idx]}={direction}{shap_values[0][idx]:.2f}")

                return f"SHAP: {' | '.join(parts)}"
            except Exception:
                pass

        # Fallback: читаемое текстовое объяснение
        intensity = features.get("estimated_intensity", 0)
        dist = features.get("distance_to_epicenter_km", 0)
        vuln = features.get("vulnerability_score", 0)
        exposure = features.get("district_exposure_score", 0)
        fragility = features.get("district_fragility_score", 0)
        pop = features.get("population_total", 0)
        old_bld = features.get("old_building_ratio", 0)

        if fatalities > 100:
            risk_level = "КРИТИЧЕСКИЙ"
        elif fatalities > 10:
            risk_level = "ВЫСОКИЙ"
        elif fatalities > 0:
            risk_level = "Умеренный"
        else:
            risk_level = "Низкий"

        reasons = []
        if intensity > 7:
            reasons.append(f"высокая интенсивность ({intensity:.1f} MMI)")
        if dist < 5:
            reasons.append(f"близость к эпицентру ({dist:.0f} км)")
        if vuln > 0.5:
            reasons.append(f"высокая уязвимость ({vuln:.2f})")
        if old_bld > 0.3:
            reasons.append(f"старые здания ({old_bld:.0%})")
        if exposure > 0.5:
            reasons.append(f"высокая экспозиция ({exposure:.2f})")
        if fragility > 0.4:
            reasons.append(f"хрупкость инфраструктуры ({fragility:.2f})")

        if not reasons:
            reasons.append("низкие факторы риска")

        return f"Риск: {risk_level}. Причины: {', '.join(reasons)}"

    def _heuristic_predict(self, features_list: List[Dict]) -> List[Dict]:
        """Эвристический прогноз без ML моделей."""
        predictions = []
        for f in features_list:
            intensity = f["estimated_intensity"]
            pop = f["population_total"]
            bld = f["building_count"]
            vuln = f["vulnerability_score"]

            if intensity < 3:
                fatalities, econ_loss, buildings = 0, 0, 0
            elif intensity < 4:
                fatalities = max(0, int((intensity - 3) * pop / 500000 * vuln))
                econ_loss = max(0, (intensity - 2) * bld * 500 * vuln)
                buildings = max(0, int((intensity - 3) * bld / 500 * vuln))
            elif intensity < 5:
                fatalities = max(0, int((intensity - 3.5) * pop / 100000 * vuln))
                econ_loss = max(0, (intensity - 2) * bld * 2000 * vuln)
                buildings = max(0, int((intensity - 3.5) * bld / 200 * vuln))
            elif intensity < 6:
                fatalities = max(0, int((intensity - 4) * pop / 20000 * vuln))
                econ_loss = max(0, (intensity - 3) * bld * 5000 * vuln)
                buildings = max(0, int((intensity - 4) * bld / 80 * vuln))
            elif intensity < 7:
                fatalities = max(0, int((intensity - 4.5) * pop / 5000 * vuln))
                econ_loss = max(0, (intensity - 3) * bld * 10000 * vuln)
                buildings = max(0, int((intensity - 4.5) * bld / 30 * vuln))
            elif intensity < 8:
                fatalities = max(0, int((intensity - 5) * pop / 1000 * vuln))
                econ_loss = max(0, (intensity - 4) * bld * 20000 * vuln)
                buildings = max(0, int((intensity - 5) * bld / 10 * vuln))
            else:
                fatalities = max(0, int((intensity - 5.5) * pop / 500 * vuln))
                econ_loss = max(0, (intensity - 4) * bld * 50000 * vuln)
                buildings = max(0, int((intensity - 5.5) * bld / 5 * vuln))

            resources = self._calculate_resources(fatalities, econ_loss, buildings)
            explanation = self._explain(f, np.zeros((1, len(FEATURE_COLUMNS))), fatalities, econ_loss)

            predictions.append({
                "district_id": f["district_id"],
                "district_name": f.get("district_name", ""),
                "city_name": f.get("city_name", ""),
                "est_fatalities": round(fatalities, 2),
                "est_fatalities_95ci": [round(max(0, fatalities * 0.3), 2), round(fatalities * 2.0, 2)],
                "est_economic_loss": round(econ_loss, 2),
                "est_buildings_damaged": round(buildings, 2),
                "confidence_score": 0.5,
                "recommended_resources": resources,
                "explanation": explanation,
                "data_sources_used": ["heuristic_fallback"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "is_heuristic": True,
            })

        predictions.sort(key=lambda x: x["est_fatalities"], reverse=True)
        return predictions

    def _get_risk_level(self, fatalities: float) -> str:
        """Определение уровня риска."""
        if fatalities > 100:
            return "critical"
        elif fatalities > 10:
            return "high"
        elif fatalities > 0:
            return "moderate"
        else:
            return "low"

    def _calculate_resources(self, fatalities: float, econ_loss: float, buildings: float) -> Dict:
        """Расчёт рекомендованных ресурсов."""
        affected = max(fatalities * 4, 1)
        rescue_teams = max(1, int(affected / 10))
        medical_kits = max(10, int(affected * 0.5))
        temporary_shelters = max(0, int(buildings / 5))

        if econ_loss > 1_000_000:
            rescue_teams = int(rescue_teams * 1.5)
            medical_kits = int(medical_kits * 1.5)
            temporary_shelters = int(temporary_shelters * 1.5)

        return {
            "rescue_teams": rescue_teams,
            "medical_kits": medical_kits,
            "temporary_shelters": temporary_shelters,
        }

    def _get_data_sources(self) -> List[str]:
        """Список источников данных."""
        sources = ["GADM (districts)", "WorldPop (population)", "NOAA NCEI (impacts)"]
        if self.models_loaded:
            sources.append("XGBoost/LightGBM (ML models)")
        if self.shap_explainer:
            sources.append("SHAP (explainability)")
        return sources
