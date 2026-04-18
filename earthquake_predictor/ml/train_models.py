"""
Обучение всех ML моделей с cross-validation, сохранением метрик и versioning.
"""
import numpy as np
import joblib
import json
import logging
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
import xgboost as xgb
import lightgbm as lgb

from utils.config import MODEL_PARAMS, MODELS_DIR, TEST_SIZE, RANDOM_STATE, CV_FOLDS
from ml.preprocessing import FEATURE_COLUMNS
from database.database import Database

logger = logging.getLogger(__name__)


class EarthquakeMLModels:
    """Обучение и управление всеми моделями с CV и сохранением метрик."""

    def __init__(self):
        self.fatalities_classifier = None
        self.fatalities_regressor = None
        self.economic_loss_regressor = None
        self.buildings_regressor = None
        self.metrics = {}

    def train_all(
        self,
        X_train, y_fc_train, y_fr_train, y_el_train, y_bd_train,
        X_test, y_fc_test, y_fr_test, y_el_test, y_bd_test,
    ):
        """Обучение всех моделей с CV."""
        logger.info("=== ОБУЧЕНИЕ ВСЕХ МОДЕЛЕЙ ===")

        # 1. Classifier
        self._train_classifier(X_train, y_fc_train, X_test, y_fc_test)

        # 2. Fatality Regressor
        self._train_fatality_regressor(X_train, y_fr_train, X_test, y_fr_test)

        # 3. Economic Loss Regressor
        self._train_economic_loss_regressor(X_train, y_el_train, X_test, y_el_test)

        # 4. Buildings Regressor
        self._train_buildings_regressor(X_train, y_bd_train, X_test, y_bd_test)

        # Сохраняем модели и метрики
        self.save_models()
        self._save_metrics_to_db()
        logger.info("=== ВСЕ МОДЕЛИ ОБУЧЕНЫ ===")

    def _cv_score(self, model, X, y, scoring: str, cv: int = CV_FOLDS):
        """Cross-validation score."""
        try:
            scores = cross_val_score(model, X, y, cv=min(cv, len(y)), scoring=scoring)
            return float(np.mean(scores)), float(np.std(scores))
        except Exception as e:
            logger.warning(f"CV ошибка ({scoring}): {e}")
            return 0.0, 0.0

    def _train_classifier(self, X_train, y_train, X_test, y_test):
        """Обучение классификатора жертв с CV."""
        params = MODEL_PARAMS["fatalities_classifier"]
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        # Test метрики
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if len(model.classes_) > 1 else y_pred

        test_metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0),
        }

        # CV метрики
        cv_mean, cv_std = self._cv_score(model, X_train, y_train, "roc_auc")

        self.metrics["fatalities_classifier"] = {
            "test": test_metrics,
            "cv_roc_auc": {"mean": cv_mean, "std": cv_std},
        }
        self.fatalities_classifier = model
        logger.info(f"Classifier test: {test_metrics}")

    def _train_fatality_regressor(self, X_train, y_train, X_test, y_test):
        """Обучение регрессора жертв (только positive)."""
        pos_mask = y_train > 0
        if pos_mask.sum() < 5:
            logger.warning("Мало положительных примеров для регрессора жертв")
            return

        X_train_pos = X_train[pos_mask]
        y_train_pos = y_train[pos_mask]

        pos_mask_test = y_test > 0
        if pos_mask_test.sum() > 0:
            X_test_pos = X_test[pos_mask_test]
            y_test_pos = y_test[pos_mask_test]
        else:
            X_test_pos = X_test
            y_test_pos = y_test

        params = MODEL_PARAMS["fatalities_regressor"]
        model = xgb.XGBRegressor(**params)
        model.fit(X_train_pos, y_train_pos, eval_set=[(X_test_pos, y_test_pos)], verbose=False)

        y_pred = np.maximum(0, model.predict(X_test_pos))

        self.metrics["fatalities_regressor"] = {
            "test": {
                "mae": float(mean_absolute_error(y_test_pos, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test_pos, y_pred))),
                "r2": float(r2_score(y_test_pos, y_pred)),
            },
            "cv_r2": dict(zip(["mean", "std"], self._cv_score(model, X_train_pos, y_train_pos, "r2"))),
        }
        self.fatalities_regressor = model

    def _train_economic_loss_regressor(self, X_train, y_train, X_test, y_test):
        """Обучение регрессора экономического ущерба с log-transform."""
        y_train_log = np.log1p(np.maximum(0, y_train))
        y_test_log = np.log1p(np.maximum(0, y_test))

        params = MODEL_PARAMS["economic_loss_regressor"]
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train_log, eval_set=[(X_test, y_test_log)], verbose=False)

        y_pred_log = model.predict(X_test)
        y_pred = np.expm1(y_pred_log)
        y_pred = np.maximum(0, y_pred)
        y_test_orig = np.expm1(y_test_log)

        self.metrics["economic_loss_regressor"] = {
            "test": {
                "mae": float(mean_absolute_error(y_test_orig, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test_orig, y_pred))),
                "r2": float(r2_score(y_test_orig, y_pred)),
            },
            "cv_r2": dict(zip(["mean", "std"], self._cv_score(model, X_train, y_train_log, "r2"))),
        }
        self.economic_loss_regressor = model

    def _train_buildings_regressor(self, X_train, y_train, X_test, y_test):
        """Обучение регрессора разрушенных зданий."""
        params = MODEL_PARAMS["buildings_regressor"]
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)])

        y_pred = np.maximum(0, model.predict(X_test))

        self.metrics["buildings_regressor"] = {
            "test": {
                "mae": float(mean_absolute_error(y_test, y_pred)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "r2": float(r2_score(y_test, y_pred)),
            },
            "cv_r2": dict(zip(["mean", "std"], self._cv_score(model, X_train, y_train, "r2"))),
        }
        self.buildings_regressor = model

    def _save_metrics_to_db(self):
        """Сохранение всех метрик в БД."""
        db = Database()
        for model_name, metrics_data in self.metrics.items():
            for metric_type, metrics in metrics_data.items():
                if isinstance(metrics, dict):
                    for metric_name, value in metrics.items():
                        if isinstance(value, (int, float)):
                            db.save_model_metric(
                                model_name, metric_type, metric_name,
                                float(value), "test" if metric_type == "test" else "cv",
                            )
        logger.info("Метрики сохранены в БД")

    def save_models(self, metadata: dict = None):
        """Сохранение моделей + version metadata."""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if self.fatalities_classifier:
            joblib.dump(self.fatalities_classifier, MODELS_DIR / "fatalities_classifier.pkl")
        if self.fatalities_regressor:
            joblib.dump(self.fatalities_regressor, MODELS_DIR / "fatalities_regressor.pkl")
        if self.economic_loss_regressor:
            joblib.dump(self.economic_loss_regressor, MODELS_DIR / "economic_loss_regressor.pkl")
        if self.buildings_regressor:
            joblib.dump(self.buildings_regressor, MODELS_DIR / "buildings_regressor.pkl")

        # Model registry / versioning
        version_info = {
            "version": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "created_at": datetime.now().isoformat(),
            "n_features": len(FEATURE_COLUMNS),
            "feature_columns": FEATURE_COLUMNS,
            "model_params": {
                "fatalities_classifier": MODEL_PARAMS["fatalities_classifier"],
                "fatalities_regressor": MODEL_PARAMS["fatalities_regressor"],
                "economic_loss_regressor": MODEL_PARAMS["economic_loss_regressor"],
                "buildings_regressor": MODEL_PARAMS["buildings_regressor"],
            },
            "metrics": self.metrics,
        }
        if metadata:
            version_info.update(metadata)

        with open(MODELS_DIR / "model_registry.json", "w", encoding="utf-8") as f:
            json.dump(version_info, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Модели сохранены (version {version_info['version']})")

    def load_models(self) -> bool:
        """Загрузка моделей (частичная — если какие-то отсутствуют)."""
        loaded_count = 0
        try:
            p = MODELS_DIR / "fatalities_classifier.pkl"
            if p.exists():
                self.fatalities_classifier = joblib.load(p)
                loaded_count += 1
            p = MODELS_DIR / "fatalities_regressor.pkl"
            if p.exists():
                self.fatalities_regressor = joblib.load(p)
                loaded_count += 1
            p = MODELS_DIR / "economic_loss_regressor.pkl"
            if p.exists():
                self.economic_loss_regressor = joblib.load(p)
                loaded_count += 1
            p = MODELS_DIR / "buildings_regressor.pkl"
            if p.exists():
                self.buildings_regressor = joblib.load(p)
                loaded_count += 1

            if loaded_count > 0:
                logger.info(f"Загружено {loaded_count}/4 моделей")
                return True
        except Exception as e:
            logger.warning(f"Ошибка загрузки моделей: {e}")
        return False
