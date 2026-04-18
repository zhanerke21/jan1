"""
Ансамбль моделей для оценки неопределённости (95% доверительный интервал).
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


class EnsembleRegressor:
    """
    Ансамбль из N моделей LightGBM для оценки неопределённости.
    Использует квантили прогнозов для получения 95% доверительного интервала.
    """

    MODEL_DIR = MODELS_DIR / "ensemble"
    N_MODELS = 10

    def __init__(
        self,
        n_models: int = N_MODELS,
        params: Optional[Dict] = None,
    ):
        self.n_models = n_models
        self.params = params or MODEL_PARAMS["mortality_regressor"]
        self.models: List[lgb.LGBMRegressor] = []
        self.is_fitted = False

    def _initialize_models(self):
        """Инициализация всех моделей в ансамбле."""
        self.models = []
        for i in range(self.n_models):
            model_params = self.params.copy()
            model_params["random_state"] = RANDOM_SEED + i
            # Добавляем случайность через subsample
            model_params["subsample"] = 0.8
            model_params["colsample_bytree"] = 0.8

            model = lgb.LGBMRegressor(**model_params)
            self.models.append(model)

        self.is_fitted = False
        logger.info(f"Ансамбль инициализирован: {self.n_models} моделей")

    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Обучение ансамбля.

        Args:
            X: Признаки
            y: Целевая переменная
        """
        self._initialize_models()

        for i, model in enumerate(self.models):
            # Для каждой модели используем бутстрап-выборку
            np.random.seed(RANDOM_SEED + i)
            n_samples = len(X)
            indices = np.random.choice(n_samples, size=n_samples, replace=True)

            X_boot = X[indices]
            y_boot = y[indices]

            model.fit(X_boot, y_boot)
            logger.debug(f"Модель {i+1}/{self.n_models} обучена")

        self.is_fitted = True
        logger.info(f"Ансамбль обучен: {self.n_models} моделей на {len(X)} примерах")

    def predict(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Предсказание с оценкой неопределённости.

        Args:
            X: Признаки

        Returns:
            Словарь с:
                - mean: среднее предсказание
                - std: стандартное отклонение
                - ci_lower: нижняя граница 95% CI
                - ci_upper: верхняя граница 95% CI
                - predictions: все предсказания отдельных моделей
        """
        if not self.is_fitted:
            raise RuntimeError("Ансамбль не обучен. Сначала вызовите fit()")

        # Предсказания всех моделей
        all_predictions = []
        for model in self.models:
            preds = model.predict(X)
            all_predictions.append(np.maximum(0, preds))  # неотрицательные

        all_predictions = np.array(all_predictions)  # (n_models, n_samples)

        # Статистики
        mean_pred = np.mean(all_predictions, axis=0)
        std_pred = np.std(all_predictions, axis=0)

        # 95% доверительный интервал (2.5 и 97.5 перцентили)
        ci_lower = np.percentile(all_predictions, 2.5, axis=0)
        ci_upper = np.percentile(all_predictions, 97.5, axis=0)

        return {
            "mean": mean_pred,
            "std": std_pred,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "predictions": all_predictions,
        }

    def predict_mean(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание только среднего значения.

        Args:
            X: Признаки

        Returns:
            Среднее предсказание ансамбля
        """
        result = self.predict(X)
        return result["mean"]

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Средняя важность признаков по всем моделям.

        Returns:
            Словарь {feature_name: importance}
        """
        if not self.is_fitted or not self.models:
            return {}

        feature_names = get_feature_names()
        all_importances = []

        for model in self.models:
            importances = model.feature_importances_
            all_importances.append(importances)

        mean_importances = np.mean(all_importances, axis=0)

        return {
            name: float(imp)
            for name, imp in zip(feature_names, mean_importances)
        }

    def save(self, directory: Optional[Path] = None):
        """Сохранение всех моделей ансамбля."""
        if not self.is_fitted:
            logger.warning("Ансамбль не обучен. Сохранение отменено.")
            return

        save_dir = directory or self.MODEL_DIR
        save_dir.mkdir(parents=True, exist_ok=True)

        for i, model in enumerate(self.models):
            model_path = save_dir / f"model_{i}.pkl"
            joblib.dump(model, model_path)

        logger.info(f"Ансамбль сохранён в {save_dir}")

    def load(self, directory: Optional[Path] = None) -> bool:
        """Загрузка всех моделей ансамбля."""
        load_dir = directory or self.MODEL_DIR

        self.models = []
        for i in range(self.n_models):
            model_path = load_dir / f"model_{i}.pkl"
            if not model_path.exists():
                logger.warning(f"Файл модели не найден: {model_path}")
                return False

            model = joblib.load(model_path)
            self.models.append(model)

        self.is_fitted = True
        logger.info(f"Ансамбль загружен из {load_dir}")
        return True
