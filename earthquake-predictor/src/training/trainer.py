"""
Модуль для обучения и валидации всех моделей.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
import logging

from src.config import CV_FOLDS, RANDOM_SEED
from src.models.mortality_classifier import MortalityClassifier
from src.models.mortality_regressor import MortalityRegressor
from src.models.damage_regressor import DamageRegressor
from src.models.buildings_regressor import BuildingsRegressor
from src.models.ensemble import EnsembleRegressor
from src.features.feature_engineering import get_feature_names

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Обучение и валидация всех моделей с использованием GroupKFold.
    """

    def __init__(self):
        self.classifier = MortalityClassifier()
        self.mortality_reg = MortalityRegressor()
        self.damage_reg = DamageRegressor()
        self.buildings_reg = BuildingsRegressor()
        self.ensemble = EnsembleRegressor()

        self.metrics = {}

    def prepare_training_data(
        self,
        features_df: pd.DataFrame,
        targets_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Подготовка данных для обучения.

        Args:
            features_df: DataFrame с признаками
            targets_df: DataFrame с целевыми переменрами
                (fatalities, econ_loss, buildings_damaged, district_id)

        Returns:
            X, y_class, y_reg, groups
        """
        feature_names = get_feature_names()
        X = features_df[feature_names].values

        # Классификация: есть жертвы или нет
        y_fatalities = targets_df["fatalities"].values
        y_class = (y_fatalities > 0).astype(int)

        # Для регрессии используем только примеры с жертвами > 0
        # но для простоты обучаем на всех (модель сама научится предсказывать 0)
        y_mortality = np.maximum(0, y_fatalities)
        y_damage = np.log(targets_df.get("econ_loss", pd.Series(0)).values + 1)
        y_buildings = np.maximum(0, targets_df.get("buildings_damaged", pd.Series(0)).values)

        groups = targets_df.get("district_id", None)
        if groups is not None:
            groups = groups.values

        return X, y_class, y_mortality, y_damage, y_buildings, groups

    def train_with_cv(
        self,
        X: np.ndarray,
        y_class: np.ndarray,
        y_mortality: np.ndarray,
        y_damage: np.ndarray,
        y_buildings: np.ndarray,
        groups: Optional[np.ndarray] = None,
        n_folds: int = CV_FOLDS,
    ) -> Dict:
        """
        Обучение с кросс-валидацией (GroupKFold).

        Args:
            X: Признаки
            y_class: Классы (0/1) для классификатора
            y_mortality: Число жертв для регрессора
            y_damage: Log(ущерб) для регрессора ущерба
            y_buildings: Число разрушенных зданий
            groups: Группы для GroupKFold (district_id)
            n_folds: Количество фолдов

        Returns:
            Словарь с метриками по каждому фолду
        """
        if groups is None:
            groups = np.zeros(len(X))  # без групп

        gkf = GroupKFold(n_splits=n_folds)

        fold_metrics = []

        for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(X, y_class, groups)):
            logger.info(f"Фолд {fold_idx + 1}/{n_folds}")

            X_train, X_val = X[train_idx], X[val_idx]
            y_class_train, y_class_val = y_class[train_idx], y_class[val_idx]
            y_mort_train, y_mort_val = y_mortality[train_idx], y_mortality[val_idx]
            y_damage_train, y_damage_val = y_damage[train_idx], y_damage[val_idx]
            y_build_train, y_build_val = y_buildings[train_idx], y_buildings[val_idx]

            # Обучение классификатора
            self.classifier.initialize_model()
            self.classifier.fit(X_train, y_class_train, eval_set=[(X_val, y_class_val)])

            # Обучение регрессоров
            self.mortality_reg.initialize_model()
            self.mortality_reg.fit(X_train, y_mort_train, eval_set=[(X_val, y_mort_val)])

            self.damage_reg.initialize_model()
            self.damage_reg.fit(X_train, y_damage_train, eval_set=[(X_val, y_damage_val)])

            self.buildings_reg.initialize_model()
            self.buildings_reg.fit(X_train, y_build_train, eval_set=[(X_val, y_build_val)])

            # Оценка метрик
            fold_metrics.append(
                self._evaluate_fold(
                    X_val, y_class_val, y_mort_val, y_damage_val, y_build_val
                )
            )

        # Агрегация метрик
        self.metrics = self._aggregate_metrics(fold_metrics)
        logger.info(f"Обучение завершено. Метрики: {self.metrics}")

        return self.metrics

    def _evaluate_fold(
        self,
        X_val: np.ndarray,
        y_class_val: np.ndarray,
        y_mort_val: np.ndarray,
        y_damage_val: np.ndarray,
        y_build_val: np.ndarray,
    ) -> Dict:
        """Оценка метрик на одном фолде."""
        metrics = {}

        # Классификация
        y_class_pred = self.classifier.predict(X_val)
        y_class_proba = self.classifier.predict_proba(X_val)[:, 1]

        metrics["classification"] = {
            "accuracy": float(accuracy_score(y_class_val, y_class_pred)),
            "precision": float(precision_score(y_class_val, y_class_pred, zero_division=0)),
            "recall": float(recall_score(y_class_val, y_class_pred, zero_division=0)),
            "f1": float(f1_score(y_class_val, y_class_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_class_val, y_class_proba)),
        }

        # Регрессия жертв (только для примеров с жертвами > 0)
        positive_mask = y_mort_val > 0
        if positive_mask.sum() > 0:
            y_mort_pred = self.mortality_reg.predict(X_val[positive_mask])
            metrics["mortality_regression"] = {
                "mae": float(mean_absolute_error(y_mort_val[positive_mask], y_mort_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_mort_val[positive_mask], y_mort_pred))),
                "r2": float(r2_score(y_mort_val[positive_mask], y_mort_pred)),
            }
        else:
            metrics["mortality_regression"] = {"mae": 0.0, "rmse": 0.0, "r2": 0.0}

        # Регрессия ущерба
        y_damage_pred_log = self.damage_reg.predict_log(X_val)
        metrics["damage_regression"] = {
            "mae": float(mean_absolute_error(y_damage_val, y_damage_pred_log)),
            "rmse": float(np.sqrt(mean_squared_error(y_damage_val, y_damage_pred_log))),
            "r2": float(r2_score(y_damage_val, y_damage_pred_log)),
        }

        # Регрессия зданий
        y_build_pred = self.buildings_reg.predict(X_val)
        metrics["buildings_regression"] = {
            "mae": float(mean_absolute_error(y_build_val, y_build_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_build_val, y_build_pred))),
            "r2": float(r2_score(y_build_val, y_build_pred)),
        }

        return metrics

    def _aggregate_metrics(self, fold_metrics_list: List[Dict]) -> Dict:
        """Агрегация метрик по всем фолдам."""
        aggregated = {}

        for metric_type in ["classification", "mortality_regression", "damage_regression", "buildings_regression"]:
            aggregated[metric_type] = {}
            for metric_name in fold_metrics_list[0][metric_type].keys():
                values = [fm[metric_type][metric_name] for fm in fold_metrics_list]
                aggregated[metric_type][metric_name] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                }

        return aggregated

    def train_final_models(
        self,
        X: np.ndarray,
        y_class: np.ndarray,
        y_mortality: np.ndarray,
        y_damage: np.ndarray,
        y_buildings: np.ndarray,
    ):
        """
        Финальное обучение всех моделей на всех данных.

        Args:
            X: Все признаки
            y_class: Классы (0/1)
            y_mortality: Число жертв
            y_damage: Log(ущерб)
            y_buildings: Число разрушенных зданий
        """
        logger.info("Финальное обучение всех моделей на всех данных...")

        # Классификатор
        self.classifier.initialize_model()
        self.classifier.fit(X, y_class)
        self.classifier.save()

        # Регрессор жертв
        self.mortality_reg.initialize_model()
        self.mortality_reg.fit(X, y_mortality)
        self.mortality_reg.save()

        # Регрессор ущерба
        self.damage_reg.initialize_model()
        self.damage_reg.fit(X, y_damage)
        self.damage_reg.save()

        # Регрессор зданий
        self.buildings_reg.initialize_model()
        self.buildings_reg.fit(X, y_buildings)
        self.buildings_reg.save()

        # Ансамбль для оценки неопределённости
        self.ensemble.fit(X, y_mortality)
        self.ensemble.save()

        logger.info("Все модели сохранены")

    def get_metrics_report(self) -> str:
        """
        Генерация текстового отчёта с метриками.

        Returns:
            Текстовый отчёт
        """
        if not self.metrics:
            return "Метрики ещё не рассчитаны."

        report = "=== МЕТРИКИ МОДЕЛЕЙ ===\n\n"

        for metric_type, metrics in self.metrics.items():
            report += f"{metric_type}:\n"
            for metric_name, values in metrics.items():
                report += f"  {metric_name}: {values['mean']:.4f} ± {values['std']:.4f}\n"
            report += "\n"

        return report
