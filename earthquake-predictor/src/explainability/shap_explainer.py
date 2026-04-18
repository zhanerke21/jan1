"""
Модуль для объяснимости моделей с использованием SHAP.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

from src.features.feature_engineering import get_feature_names

logger = logging.getLogger(__name__)


class SHAPExplainer:
    """
    SHAP объяснения для моделей (глобальные и локальные).
    """

    def __init__(self):
        self.explainer = None
        self.is_ready = False

    def initialize_explainer(self, model):
        """
        Инициализация SHAP explainer для модели.

        Args:
            model: Обученная модель (XGBoost или LightGBM)
        """
        try:
            import shap
            self.explainer = shap.TreeExplainer(model)
            self.is_ready = True
            logger.info("SHAP Explainer инициализирован")
        except ImportError:
            logger.warning("SHAP не установлен. Объяснения недоступны.")
            self.is_ready = False

    def explain_local(
        self,
        X: np.ndarray,
        model,
        top_n: int = 5,
    ) -> Dict:
        """
        Локальное объяснение для одного или нескольких примеров.

        Args:
            X: Признаки (n_samples, n_features)
            model: Обученная модель
            top_n: Количество топ признаков

        Returns:
            Словарь с локальными объяснениями
        """
        if not self.is_ready:
            self.initialize_explainer(model)

        if not self.is_ready:
            return {"error": "SHAP не доступен"}

        feature_names = get_feature_names()
        shap_values = self.explainer.shap_values(X)

        explanations = []

        # Обработка каждого примера
        for i in range(X.shape[0]):
            if shap_values.ndim == 2:
                values = shap_values[i]
            else:
                # Для мультиклассовой классификации
                values = shap_values[:, i]

            # Сортировка по абсолютному значению
            abs_values = np.abs(values)
            top_indices = np.argsort(abs_values)[::-1][:top_n]

            feature_contributions = []
            for idx in top_indices:
                feature_contributions.append(
                    {
                        "feature": feature_names[idx],
                        "shap_value": round(float(values[idx]), 4),
                        "abs_contribution": round(float(abs_values[idx]), 4),
                    }
                )

            explanations.append(
                {
                    "sample_index": i,
                    "base_value": round(float(self.explainer.expected_value), 4),
                    "feature_contributions": feature_contributions,
                    "text_explanation": self._generate_text_explanation(
                        feature_contributions
                    ),
                }
            )

        return explanations[0] if len(explanations) == 1 else explanations

    def explain_global(
        self,
        X: np.ndarray,
        model,
        top_n: int = 5,
    ) -> Dict:
        """
        Глобальное объяснение (средняя важность признаков).

        Args:
            X: Признаки
            model: Обученная модель
            top_n: Количество топ признаков

        Returns:
            Словарь с глобальной важностью признаков
        """
        if not self.is_ready:
            self.initialize_explainer(model)

        if not self.is_ready:
            return {"error": "SHAP не доступен"}

        feature_names = get_feature_names()
        shap_values = self.explainer.shap_values(X)

        if shap_values.ndim == 2:
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        else:
            mean_abs_shap = np.mean(np.abs(shap_values), axis=(0, 2))

        # Сортировка
        top_indices = np.argsort(mean_abs_shap)[::-1][:top_n]

        global_importance = []
        for idx in top_indices:
            global_importance.append(
                {
                    "feature": feature_names[idx],
                    "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
                }
            )

        return {
            "global_feature_importance": global_importance,
            "text_summary": self._generate_global_text(global_importance),
        }

    def _generate_text_explanation(
        self, feature_contributions: List[Dict]
    ) -> str:
        """
        Генерация текстового объяснения.

        Args:
            feature_contributions: Список вкладов признаков

        Returns:
            Текстовое объяснение
        """
        parts = []
        for fc in feature_contributions:
            direction = "+" if fc["shap_value"] > 0 else ""
            parts.append(
                f"{fc['feature']}: {direction}{fc['shap_value']:.3f}"
            )

        return " | ".join(parts)

    def _generate_global_text(
        self, global_importance: List[Dict]
    ) -> str:
        """
        Генерация текстового резюме глобальной важности.

        Args:
            global_importance: Глобальная важность признаков

        Returns:
            Текстовое резюме
        """
        parts = []
        for gi in global_importance:
            parts.append(f"{gi['feature']} ({gi['mean_abs_shap']:.3f})")

        return f"Топ признаки: {', '.join(parts)}"


def get_shap_explanation_for_prediction(
    model,
    X: np.ndarray,
    sample_index: int = 0,
    top_n: int = 5,
) -> Dict:
    """
    Удобная функция для получения SHAP объяснения одного предсказания.

    Args:
        model: Обученная модель
        X: Признаки
        sample_index: Индекс примера
        top_n: Количество топ признаков

    Returns:
        Словарь с объяснением
    """
    explainer = SHAPExplainer()
    local_explanation = explainer.explain_local(X, model, top_n=top_n)

    if "error" in local_explanation:
        return local_explanation

    return {
        "sample_index": sample_index,
        "base_value": local_explanation.get("base_value", 0),
        "top_features": local_explanation.get("feature_contributions", []),
        "text_explanation": local_explanation.get("text_explanation", ""),
    }
