"""
Evaluation module: строгая валидация с event-based split, ablation, baseline.
"""
import numpy as np
import json
import logging
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
)

logger = logging.getLogger(__name__)


def event_based_train_test_split(
    df, y_fc, y_fr, y_el, y_bd,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Train/test split по событиям (event_id).
    Гарантирует что одно и то же землетрясение не попадает одновременно в train и test.

    Returns:
        df_train, df_test, y_fc_train, y_fc_test, y_fr_train, y_fr_test,
        y_el_train, y_el_test, y_bd_train, y_bd_test, event_ids
    """
    event_ids = df.get('event_id', df.get('source', None))
    if event_ids is None:
        # Fallback: обычный split
        from sklearn.model_selection import train_test_split
        return train_test_split(
            df, y_fc, y_fr, y_el, y_bd,
            test_size=test_size, random_state=random_state,
            stratify=y_fc if len(np.unique(y_fc)) > 1 else None,
        ), None

    # Группируем по event_id
    unique_events = df['event_id'].unique()
    np.random.seed(random_state)
    np.random.shuffle(unique_events)

    n_test_events = max(1, int(len(unique_events) * test_size))
    test_event_ids = set(unique_events[:n_test_events])

    is_test = df['event_id'].isin(test_event_ids)
    is_train = ~is_test

    df_train = df[is_train].reset_index(drop=True)
    df_test = df[is_test].reset_index(drop=True)
    y_fc_train, y_fc_test = y_fc[is_train.values], y_fc[is_test.values]
    y_fr_train, y_fr_test = y_fr[is_train.values], y_fr[is_test.values]
    y_el_train, y_el_test = y_el[is_train.values], y_el[is_test.values]
    y_bd_train, y_bd_test = y_bd[is_train.values], y_bd[is_test.values]

    return (
        df_train, df_test,
        y_fc_train, y_fc_test, y_fr_train, y_fr_test,
        y_el_train, y_el_test, y_bd_train, y_bd_test
    ), test_event_ids


def run_ablation_study(
    X_train, X_test, y_train, y_test,
    model_class, model_params,
    feature_columns,
    feature_groups: dict,
):
    """
    Ablation study: убираем группы признаков по одной и смотрим деградацию.

    Args:
        feature_groups: {"name": [col_indices], ...}
    """
    results = {}

    # Full model
    model = model_class(**model_params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred = np.maximum(0, y_pred)

    results["full_model"] = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }

    # Ablations
    for group_name, col_indices in feature_groups.items():
        mask = np.ones(X_train.shape[1], dtype=bool)
        mask[col_indices] = False

        X_train_abl = X_train[:, mask]
        X_test_abl = X_test[:, mask]

        model_abl = model_class(**model_params)
        try:
            model_abl.fit(X_train_abl, y_train)
            y_pred_abl = np.maximum(0, model_abl.predict(X_test_abl))

            results[f"without_{group_name}"] = {
                "mae": float(mean_absolute_error(y_test, y_pred_abl)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_abl))),
                "r2": float(r2_score(y_test, y_pred_abl)),
                "delta_r2": float(r2_score(y_test, y_pred_abl) - results["full_model"]["r2"]),
            }
        except Exception as e:
            logger.warning(f"Ablation {group_name} failed: {e}")

    return results


def run_baseline_comparison(
    y_test, y_train,
    model_predictions,
):
    """
    Сравнение с baseline (predict mean).

    Returns:
        dict с baseline metrics и improvement.
    """
    baseline_pred = np.array([np.mean(y_train)] * len(y_test))
    baseline_mae = float(mean_absolute_error(y_test, baseline_pred))
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_pred)))
    baseline_r2 = float(r2_score(y_test, baseline_pred))

    model_mae = float(mean_absolute_error(y_test, model_predictions))
    model_rmse = float(np.sqrt(mean_squared_error(y_test, model_predictions)))
    model_r2 = float(r2_score(y_test, model_predictions))

    return {
        "baseline": {
            "mae": round(baseline_mae, 2),
            "rmse": round(baseline_rmse, 2),
            "r2": round(baseline_r2, 4),
        },
        "model": {
            "mae": round(model_mae, 2),
            "rmse": round(model_rmse, 2),
            "r2": round(model_r2, 4),
        },
        "improvement": {
            "mae_pct": round((1 - model_mae / max(baseline_mae, 1e-10)) * 100, 1),
            "rmse_pct": round((1 - model_rmse / max(baseline_rmse, 1e-10)) * 100, 1),
            "r2_delta": round(model_r2 - baseline_r2, 4),
        },
    }


def save_evaluation_report(
    metrics: dict,
    ablation: dict,
    baselines: dict,
    data_quality: dict,
    path: Path = None,
):
    """Сохраняет полный evaluation report."""
    if path is None:
        from utils.config import MODELS_DIR
        path = MODELS_DIR / "evaluation_report.json"

    path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "generated_at": datetime.now().isoformat(),
        "data_quality": data_quality,
        "test_metrics": metrics,
        "baseline_comparison": baselines,
        "ablation_study": ablation,
    }

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    logger.info(f"Evaluation report сохранён: {path}")
    return report
