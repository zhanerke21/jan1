"""
Предобработка данных для ML.
ВАЖНО: fillna/Scaling делаются ПОСЛЕ train/test split — нет data leakage.
"""
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "magnitude", "depth_km", "distance_to_epicenter_km", "estimated_intensity",
    "population_total", "population_density", "building_count", "building_density",
    "built_up_area", "critical_facilities_count",
    "vs30_proxy", "slope_mean", "site_risk_score", "vulnerability_score",
    "mag_x_pop_density", "mag_x_bld_density",
    "intensity_x_vulnerability", "intensity_x_critical",
    # Новые районные признаки
    "old_building_ratio", "road_density", "critical_infra_density",
    "emergency_access_score", "district_exposure_score", "district_fragility_score",
]


def prepare_features(features_list: List[dict]) -> pd.DataFrame:
    """
    Преобразование списка dict в DataFrame БЕЗ fillna/scaling.
    fillna и scaling делаются ПОСЛЕ split в fit_preprocessing().
    """
    df = pd.DataFrame(features_list)
    # Проверяем что все FEATURE_COLUMNS есть
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    return df


class PreprocessingPipeline:
    """
    Pipeline предобработки, который учится на train и применяется к test.
    Нет data leakage: медиана и scaler считаются только на train.
    """

    def __init__(self):
        self.medians = {}
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Обучение preprocessing на train данных."""
        X = df[FEATURE_COLUMNS].copy()

        # Заполняем пропуски медианой train
        for col in FEATURE_COLUMNS:
            if col in X.columns:
                self.medians[col] = X[col].median()
                X[col] = X[col].fillna(self.medians[col])

        # Scaling
        X_scaled = self.scaler.fit_transform(X.values.astype(np.float32))
        self.is_fitted = True
        return X_scaled

    def save(self, path: Optional[Path] = None):
        """Сохранение preprocessor."""
        import joblib
        from pathlib import Path
        if path is None:
            path = Path(__file__).parent.parent / "models" / "preprocessor.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"medians": self.medians, "scaler": self.scaler}, path)
        logger.info(f"Preprocessor сохранён в {path}")

    def load(self, path: Optional[Path] = None) -> bool:
        """Загрузка preprocessor."""
        import joblib
        from pathlib import Path
        if path is None:
            path = Path(__file__).parent.parent / "models" / "preprocessor.pkl"
        if not path.exists():
            return False
        data = joblib.load(path)
        self.medians = data["medians"]
        self.scaler = data["scaler"]
        self.is_fitted = True
        logger.info(f"Preprocessor загружен из {path}")
        return True

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Применение preprocessing к test/inference данным."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline не обучен. Сначала вызовите fit_transform()")

        X = df[FEATURE_COLUMNS].copy()
        for col in FEATURE_COLUMNS:
            if col in X.columns:
                X[col] = X[col].fillna(self.medians.get(col, 0))

        return self.scaler.transform(X.values.astype(np.float32))


def add_real_targets(features_list: List[dict], impacts: List[dict]) -> List[dict]:
    """
    Назначение реальных target-переменных из impact данных.
    Распределяет event-level targets по районам пропорционально exposure.
    """
    if not impacts:
        # Fallback: synthetic targets если нет реальных данных
        return _add_synth_targets(features_list)

    # Создаём lookup: event_id → impact
    impact_map = {}
    for imp in impacts:
        impact_map[imp["event_id"]] = imp

    for f in features_list:
        eid = f["event_id"]
        imp = impact_map.get(eid)

        if imp:
            # Распределение event-level targets по районам пропорционально
            # population_total × vulnerability_score
            exposure = f["population_total"] * f["vulnerability_score"]
            # Нормализация будет сделана после, здесь просто присваиваем пропорцию
            total_deaths = imp.get("total_deaths", 0) or 0
            econ_loss = imp.get("economic_loss_usd", 0) or 0
            houses_damaged = (imp.get("houses_damaged", 0) or 0) + \
                            (imp.get("houses_destroyed", 0) or 0)

            # Пропорциональное распределение (упрощённое)
            f["target_fatalities"] = float(max(0, int(total_deaths * min(1.0, exposure / 1000000))))
            f["target_economic_loss"] = float(max(0, econ_loss * min(1.0, exposure / 10000000)))
            f["target_buildings_damaged"] = float(max(0, int(houses_damaged * min(1.0, exposure / 500000))))
        else:
            # Нет impact данных для этого event — 0
            f["target_fatalities"] = 0
            f["target_economic_loss"] = 0
            f["target_buildings_damaged"] = 0

    return features_list


def _add_synth_targets(features_list: List[dict]) -> List[dict]:
    """
    Синтетические targets (fallback если нет реальных impact данных).
    """
    import random
    for f in features_list:
        intensity = f["estimated_intensity"]
        pop = f["population_total"]
        bld = f["building_count"]
        vuln = f["vulnerability_score"]

        if intensity < 3:
            f["target_fatalities"] = 0
            f["target_economic_loss"] = 0
            f["target_buildings_damaged"] = 0
        elif intensity < 5:
            f["target_fatalities"] = max(0, int((intensity - 3.5) * pop / 100000 * vuln * random.uniform(0.5, 2.0)))
            f["target_economic_loss"] = max(0, (intensity - 2) * bld * 1000 * vuln * random.uniform(0.5, 2.0))
            f["target_buildings_damaged"] = max(0, int((intensity - 3.5) * bld / 200 * vuln * random.uniform(0.3, 1.5)))
        elif intensity < 7:
            f["target_fatalities"] = max(0, int((intensity - 4) * pop / 20000 * vuln * random.uniform(0.3, 2.0)))
            f["target_economic_loss"] = max(0, (intensity - 3) * bld * 5000 * vuln * random.uniform(0.5, 2.5))
            f["target_buildings_damaged"] = max(0, int((intensity - 4) * bld / 80 * vuln * random.uniform(0.5, 2.0)))
        else:
            f["target_fatalities"] = max(0, int((intensity - 5) * pop / 1000 * vuln * random.uniform(0.5, 3.0)))
            f["target_economic_loss"] = max(0, (intensity - 4) * bld * 20000 * vuln * random.uniform(0.5, 3.0))
            f["target_buildings_damaged"] = max(0, int((intensity - 5) * bld / 10 * vuln * random.uniform(0.5, 3.0)))

    return features_list
