"""
Регрессор числа погибших: LightGBM - предсказание количества жертв.
"""
import lightgbm as lgb
import numpy as np
from typing import Dict, List, Optional, Tuple
import joblib
from pathlib import Path
import logging

from src.config import MODEL_PARAMS, MODELS_DIR, RANDOM_SEED
from src.features.feature_engineering import get_feature_names

logger = logging.getLogger(__name__)


class MortalityRegressor:
    """
    Регрессор для предсказания числа погибших.
    Алгоритм: LightGBM
    """

    MODEL_PATH = MODELS_DIR / "mortality_regressor.pkl"

    def __init__(self, params: Optional[Dict] = None):
        self.params = params or MODEL_PARAMS["mortality_regressor"]
        self.params["random_state"] = RANDOM_SEED
        self.model = None
        self.is_fitted = False

    def initialize_model(self):
        """Инициализация модели LightGBM."""
        self.model = lgb.LGBMRegressor(**self.params)
        self.is_fitted = False
        logger.info("MortalityRegressor инициализирован")

    def fit(self, X: np.ndarray, y: np.ndarray, eval_set: Optional[List[Tuple]] = None):
        """
        Обучение модели.

        Args:
            X: Признаки
            y: Целевая переменная (число погибших, только > 0)
            eval_set: Набор для валидации
        """
        if self.model is None:
            self.initialize_model()

        # LightGBM использует eval_set в формате [(X_val, y_val)]
        eval_set_for_fit = None
        if eval_set:
            eval_set_for_fit = [(X_val, y_val) for X_val, y_val in eval_set]

        self.model.fit(
            X,
            y,
            eval_set=eval_set_for_fit,
        )
        self.is_fitted = True
        logger.info(f"MortalityRegressor обучен на {len(X)} примерах")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание числа погибших.

        Args:
            X: Признаки

        Returns:
            Предсказанное число погибших
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit()")
        
        predictions = self.model.predict(X)
        # Жертвы не могут быть отрицательными
        return np.maximum(0, predictions)

    def get_feature_importance(self, importance_type: str = "gain") -> Dict[str, float]:
        """
        Получение важности признаков.

        Args:
            importance_type: 'gain' или 'split'

        Returns:
            Словарь {feature_name: importance}
        """
        if not self.is_fitted or self.model is None:
            return {}

        importances = self.model.feature_importances_
        feature_names = get_feature_names()

        return {
            name: float(imp)
            for name, imp in zip(feature_names, importances)
        }

    def save(self, path: Optional[Path] = None):
        """Сохранение модели."""
        if not self.is_fitted:
            logger.warning("Модель не обучена. Сохранение отменено.")
            return

        save_path = path or self.MODEL_PATH
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, save_path)
        logger.info(f"Модель сохранена в {save_path}")

    def load(self, path: Optional[Path] = None):
        """Загрузка модели."""
        load_path = path or self.MODEL_PATH
        if not load_path.exists():
            logger.warning(f"Файл модели не найден: {load_path}")
            return False

        self.model = joblib.load(load_path)
        self.is_fitted = True
        logger.info(f"Модель загружена из {load_path}")
        return True
