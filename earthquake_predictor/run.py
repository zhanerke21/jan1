"""
Главный файл запуска системы прогнозирования землетрясений.
"""
import argparse
import sys
import logging

from utils.logging_utils import setup_logging
from utils.config import CITIES

logger = logging.getLogger(__name__)


def cmd_init(args):
    """Инициализация БД."""
    from database.init_db import init_database
    init_database()
    print("[OK] База данных инициализирована")


def cmd_etl(args):
    """Запуск ETL pipeline."""
    from etl.build_features import run_etl
    setup_logging()
    features = run_etl(years=args.years, min_magnitude=args.min_mag)
    if features:
        print(f"[OK] ETL завершён: {len(features)} пар событие×район")
    else:
        print("[!] ETL завершён без данных")


def cmd_train(args):
    """Обучение моделей на historical data с event-based split и ablation."""
    import numpy as np
    import pandas as pd
    from ml.train_models import EarthquakeMLModels
    from ml.preprocessing import prepare_features, PreprocessingPipeline, FEATURE_COLUMNS
    from ml.target_allocation import (
        load_historical_district_targets,
        build_training_dataset,
        generate_data_quality_report,
    )
    from ml.evaluation import (
        event_based_train_test_split,
        run_baseline_comparison,
        run_ablation_study,
        save_evaluation_report,
    )
    from database.database import Database
    from utils.config import TEST_SIZE, RANDOM_STATE
    import xgboost as xgb

    setup_logging()

    # 1. Инициализация БД
    from database.init_db import init_database
    init_database()

    db = Database()
    districts = db.get_all_districts()
    print(f"Районов в БД: {len(districts)}")

    # 2. Загрузка historical district-level targets
    import os
    csv_path = os.path.join(os.path.dirname(__file__), "data", "historical_earthquakes.csv")
    if not os.path.exists(csv_path):
        print("[!] historical_earthquakes.csv не найден")
        return

    historical = load_historical_district_targets(csv_path, mode="mixed_real_and_allocated")
    print(f"Historical записей: {len(historical)}")

    # 3. Data quality report
    quality = generate_data_quality_report(historical)
    print(f"\n{'='*60}")
    print("  DATA QUALITY REPORT")
    print(f"{'='*60}")
    print(f"  Total training rows: {quality['total_training_rows']}")
    print(f"  Unique events: {quality['unique_events']}")
    print(f"  Positive fatalities: {quality['positive_fatalities']} ({quality['positive_ratio_fatalities']*100:.0f}%)")
    print(f"  Positive econ_loss:  {quality['positive_economic_loss']} ({quality['positive_ratio_loss']*100:.0f}%)")
    print(f"  Positive buildings:  {quality['positive_buildings_damaged']} ({quality['positive_ratio_buildings']*100:.0f}%)")
    print(f"  Target types: {quality['target_type_distribution']}")
    print(f"  Real/expert: {quality['real_or_expert_count']}, Allocated: {quality['allocated_count']}, Proxy: {quality['proxy_count']}")

    # 4. Формирование training dataset
    features = build_training_dataset(historical, districts)
    print(f"\nTraining примеров: {len(features)}")

    if len(features) < 20:
        print("[!] Слишком мало training примеров")
        return

    # 5. Подготовка DataFrame
    df = prepare_features(features)

    # 6. Target-переменные
    y_fc = (df["target_fatalities"].values > 0).astype(np.int32)
    y_fr = df["target_fatalities"].values.astype(np.float32)
    y_el = df["target_economic_loss"].values.astype(np.float32)
    y_bd = df["target_buildings_damaged"].values.astype(np.float32)

    # 7. Event-based train/test split
    print(f"\nEvent-based train/test split...")
    split_result, test_events = event_based_train_test_split(
        df, y_fc, y_fr, y_el, y_bd, test_size=TEST_SIZE, random_state=RANDOM_STATE,
    )
    df_train, df_test, y_fc_train, y_fc_test, y_fr_train, y_fr_test, y_el_train, y_el_test, y_bd_train, y_bd_test = split_result
    print(f"  Train: {len(df_train)}, Test: {len(df_test)}")
    print(f"  Test events: {test_events}")
    print(f"  Train positive fatalities: {y_fc_train.sum()}/{len(y_fc_train)}")
    print(f"  Test positive fatalities: {y_fc_test.sum()}/{len(y_fc_test)}")

    # 8. Preprocessing
    print("\nPreprocessing (без leakage)...")
    preprocessor = PreprocessingPipeline()
    X_train = preprocessor.fit_transform(df_train)
    X_test = preprocessor.transform(df_test)
    preprocessor.save()
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    # 9. Baseline
    from sklearn.metrics import mean_absolute_error, r2_score
    baseline_mae_fr = mean_absolute_error(y_fr_test, [y_fr_train.mean()] * len(y_fr_test))
    baseline_mae_el = mean_absolute_error(y_el_test, [y_el_train.mean()] * len(y_el_test))
    baseline_mae_bd = mean_absolute_error(y_bd_test, [y_bd_train.mean()] * len(y_bd_test))

    # 10. Обучение
    print("\nОбучение моделей...")
    models = EarthquakeMLModels()
    models.train_all(X_train, y_fc_train, y_fr_train, y_el_train, y_bd_train,
                     X_test, y_fc_test, y_fr_test, y_el_test, y_bd_test)

    print("\n[ML] Метрики:")
    for name, metrics_data in models.metrics.items():
        print(f"  {name}:")
        for mtype, vals in metrics_data.items():
            print(f"    {mtype}: {vals}")

    # 11. Baseline comparison
    if models.metrics.get("fatalities_regressor", {}).get("test", {}).get("mae"):
        model_mae = models.metrics["fatalities_regressor"]["test"]["mae"]
        improvement = (1 - model_mae / baseline_mae_fr) * 100
        print(f"\n  Fatalities MAE: baseline={baseline_mae_fr:.1f}, model={model_mae:.1f} ({improvement:+.0f}%)")

    # 12. Ablation study для fatalities regressor
    if models.fatalities_regressor:
        print("\nAblation study (fatalities regressor)...")
        feature_groups = {
            "old_building_ratio": [FEATURE_COLUMNS.index("old_building_ratio")],
            "road_density": [FEATURE_COLUMNS.index("road_density")],
            "critical_infra_density": [FEATURE_COLUMNS.index("critical_infra_density")],
            "district_exposure_score": [FEATURE_COLUMNS.index("district_exposure_score")],
            "district_fragility_score": [FEATURE_COLUMNS.index("district_fragility_score")],
            "intensity_x_vulnerability": [FEATURE_COLUMNS.index("intensity_x_vulnerability")],
        }
        ablation = run_ablation_study(
            X_train, X_test, y_fr_train, y_fr_test,
            xgb.XGBRegressor,
            {"n_estimators": 100, "max_depth": 5, "learning_rate": 0.05, "random_state": RANDOM_STATE},
            FEATURE_COLUMNS,
            feature_groups,
        )
        for name, vals in ablation.items():
            delta = vals.get("delta_r2", 0)
            r2_val = vals.get('r2', 0)
            print(f"  {name:30s} R2={r2_val:.3f} (d={delta:+.3f})")
    else:
        ablation = {}

    # 13. Сохранение evaluation report
    baselines = {
        "fatalities": run_baseline_comparison(y_fr_test, y_fr_train,
            models.fatalities_regressor.predict(X_test) if models.fatalities_regressor else [y_fr_train.mean()]*len(y_fr_test)),
        "economic_loss": run_baseline_comparison(y_el_test, y_el_train,
            np.expm1(models.economic_loss_regressor.predict(X_test)) if models.economic_loss_regressor else [y_el_train.mean()]*len(y_el_test)),
    }

    save_evaluation_report(
        metrics=models.metrics,
        ablation=ablation,
        baselines=baselines,
        data_quality=quality,
    )

    print("\n[OK] Модели обучены и сохранены")


def _generate_synth_features():
    """Генерация синтетических признаков."""
    import random
    from utils.config import DISTRICTS

    features = []
    for i in range(1000):
        dist_id = random.choice(list(DISTRICTS.keys()))
        d = DISTRICTS[dist_id]
        mag = random.uniform(3.0, 8.5)
        depth = random.uniform(5, 50)
        dist_km = random.uniform(0, 150)

        features.append({
            "event_id": f"synth_{i}",
            "district_id": dist_id,
            "district_name": d["name"],
            "city_name": "Almaty" if d["city_id"] == 1 else "Chengdu",
            "magnitude": mag,
            "depth_km": depth,
            "distance_to_epicenter_km": dist_km,
            "estimated_intensity": max(0, 1.5 * np.log10(mag) - np.log10(dist_km + 1) + {"soft_clay": 1.2, "alluvial": 1.0, "rocky": 0.6}.get(d["soil_type"], 1.0)),
            "population_total": d["population"],
            "population_density": d["population"] / 50.0,
            "building_count": d["building_count"],
            "building_density": d["building_count"] / 50.0,
            "built_up_area": d["building_count"] * 0.01,
            "critical_facilities_count": 10,
            "soil_type": d["soil_type"],
            "vs30_proxy": 350,
            "slope_mean": 0,
            "site_risk_score": d["vulnerability"],
            "vulnerability_score": d["vulnerability"],
            "mag_x_pop_density": mag * d["population"] / 50.0,
            "mag_x_bld_density": mag * d["building_count"] / 50.0,
            "intensity_x_vulnerability": 0,
            "intensity_x_critical": 0,
        })
    return features


def cmd_serve(args):
    """Запуск API сервера."""
    import uvicorn
    setup_logging()
    logger.info("Запуск API сервера...")
    logger.info("Откройте браузер: http://localhost:8000")
    uvicorn.run("api.app:app", host=args.host, port=args.port, reload=True)


def cmd_predict(args):
    """Прогноз через CLI."""
    from database.database import Database
    from etl.build_features import build_features_for_prediction
    from ml.inference import InferenceEngine
    from datetime import datetime
    import json

    setup_logging()

    db = Database()
    districts = db.get_all_districts()

    earthquake = {
        "event_id": f"cli_{int(datetime.utcnow().timestamp())}",
        "source": "cli",
        "time_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "latitude": args.latitude,
        "longitude": args.longitude,
        "depth_km": args.depth,
        "magnitude": args.magnitude,
        "place": "CLI request",
        "status": "reviewed",
    }

    features = build_features_for_prediction(earthquake, districts)
    engine = InferenceEngine()
    predictions = engine.predict(features)

    print("\n" + "=" * 80)
    print("ПРОГНОЗ ПОСЛЕДСТВИЙ ЗЕМЛЕТРЯСЕНИЯ")
    print("=" * 80)
    print(f"Магнитуда: {args.magnitude}, Глубина: {args.depth} км")
    print(f"Координаты: {args.latitude}, {args.longitude}")
    print(f"Районов: {len(predictions)}")
    print("=" * 80)

    for p in predictions[:10]:
        print(f"\n{p['district_name']} ({p['city_name']})")
        print(f"  Жертвы: {p['est_fatalities']:.0f}")
        print(f"  Ущерб: ${p['est_economic_loss']:,.0f}")
        print(f"  Здания: {p['est_buildings_damaged']:.0f}")
        print(f"  Ресурсы: {p['recommended_resources']}")

    output = "prediction_result.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Сохранено в {output}")


def main():
    parser = argparse.ArgumentParser(description="Earthquake Consequences Predictor")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("init", help="Инициализация БД")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("etl", help="ETL pipeline")
    p.add_argument("--years", type=int, default=10)
    p.add_argument("--min-mag", type=float, default=4.0)
    p.set_defaults(func=cmd_etl)

    p = sub.add_parser("train", help="Обучение моделей")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("serve", help="API сервер")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("predict", help="Прогноз")
    p.add_argument("--latitude", type=float, required=True)
    p.add_argument("--longitude", type=float, required=True)
    p.add_argument("--magnitude", type=float, required=True)
    p.add_argument("--depth", type=float, default=10)
    p.set_defaults(func=cmd_predict)

    args = parser.parse_args()
    if not args.cmd:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
