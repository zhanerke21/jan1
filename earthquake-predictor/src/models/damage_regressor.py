"""
Регрессор экономического ущерба: XGBoost - предсказание econ_loss (USD).
"""
import xgboost as xgb
import numpy as np
from typing import Dict, List, Optional, Tuple
import joblib
from pathlib import Path
import logging

from src.config import MODEL_PARAMS, MODELS_DIR, RANDOM_SEED
from src.features.feature_engineering import get_feature_names

logger = logging.getLogger(__name__)


class DamageRegressor:
    """
    Регрессор для предсказания экономического ущерба.
    Алгоритм: XGBoost
    Target: log(econ_loss + 1)
    """

    MODEL_PATH = MODELS_DIR / "damage_regressor.pkl"

    def __init__(self, params: Optional[Dict] = None):
        self.params = params or MODEL_PARAMS["damage_regressor"]
        self.params["random_state"] = RANDOM_SEED
        self.model = None
        self.is_fitted = False

    def initialize_model(self):
        """Инициализация модели XGBoost."""
        self.model = xgb.XGBRegressor(**self.params)
        self.is_fitted = False
        logger.info("DamageRegressor инициализирован")

    def fit(self, X: np.ndarray, y: np.ndarray, eval_set: Optional[List[Tuple]] = None):
        """
        Обучение модели.

        Args:
            X: Признаки
            y: Целевая переменная (log(econ_loss + 1))
            eval_set: Набор для валидации
        """
        if self.model is None:
            self.initialize_model()

        self.model.fit(
            X,
            y,
            eval_set=eval_set,
            verbose=False,
        )
        self.is_fitted = True
        logger.info(f"DamageRegressor обучен на {len(X)} примерах")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание экономического ущерба.

        Args:
            X: Признаки

        Returns:
            Предсказанный ущерб в USD (обратное преобразование из log)
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit()")
        
        # Предсказание в log-пространстве
        log_predictions = self.model.predict(X)
        # Обратное преобразование: exp(y) - 1
        predictions = np.exp(log_predictions) - 1
        # Ущерб не может быть отрицательным
        return np.maximum(0, predictions)

    def predict_log(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание в log-пространстве.

        Args:
            X: Признаки

        Returns:
            Предсказанный log(econ_loss + 1)
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit()")
        return self.model.predict(X)

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Получение важности признаков.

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
