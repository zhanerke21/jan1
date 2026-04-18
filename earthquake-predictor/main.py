"""
Точка входа проекта ML-прогнозирования последствий землетрясений.

Использование:
    python main.py predict --magnitude 5.8 --latitude 43.25 --longitude 76.92 --depth 15.0
    python main.py train
    python main.py serve
"""
import argparse
import json
import sys
from datetime import datetime, timezone
import logging

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def cmd_predict(args):
    """Команда predict: прогнозирование последствий."""
    from src.prediction.predictor import EarthquakePredictor
    from src.etl.city_loader import DistrictLoader
    from src.etl.exposure import calculate_exposure

    earthquake_data = {
        "datetime": datetime.now(timezone.utc).isoformat(),
        "latitude": args.latitude,
        "longitude": args.longitude,
        "magnitude": args.magnitude,
        "depth": args.depth,
    }

    logger.info(f"Прогноз для землетрясения: {earthquake_data}")

    # Инициализация
    predictor = EarthquakePredictor()
    district_loader = DistrictLoader()

    # Загрузка моделей (если есть)
    models_loaded = predictor.load_models()
    if not models_loaded:
        logger.warning("Модели не найдены. Используются демо-прогнозы.")

    # Получение районов
    districts_df = district_loader.get_all_districts()
    exposure_df = calculate_exposure(earthquake_data, districts_df)

    if exposure_df.empty:
        print("Нет районов в радиусе влияния.")
        return

    # Прогнозирование
    predictions = predictor.predict_all_districts(
        earthquake_data, exposure_df
    )

    # Вывод результатов
    print("\n" + "=" * 80)
    print("ПРОГНОЗ ПОСЛЕДСТВИЙ ЗЕМЛЕТРЯСЕНИЯ")
    print("=" * 80)
    print(f"Магнитуда: {args.magnitude}")
    print(f"Глубина: {args.depth} км")
    print(f"Координаты: {args.latitude}, {args.longitude}")
    print(f"Затронуто районов: {len(predictions)}")
    print("=" * 80)

    for pred in predictions:
        print(f"\nРайон: {pred['district_name']} ({pred['city_name']})")
        print(f"  Ожидаемые жертвы: {pred['est_fatalities_mean']:.1f}")
        print(f"  95% ДИ: [{pred['est_fatalities_95ci'][0]:.1f}, {pred['est_fatalities_95ci'][1]:.1f}]")
        print(f"  Экономический ущерб: ${pred['est_econ_loss_mean']:,.0f}")
        print(f"  Разрушенные здания: {pred['est_buildings_damaged_mean']:.0f}")
        print(f"  Ресурсы: {pred['recommended_resources']}")

    # Сохранение в JSON
    output_file = "prediction_result.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    print(f"\nРезультаты сохранены в {output_file}")


def cmd_train(args):
    """Команда train: обучение моделей."""
    from src.training.trainer import ModelTrainer
    from src.etl.earthquake_loader import EarthquakeLoader
    from src.etl.city_loader import DistrictLoader
    from src.features.feature_engineering import prepare_features
    import numpy as np
    import pandas as pd

    logger.info("Начало обучения моделей...")

    # Загрузка данных о землетрясениях (демо)
    earthquake_loader = EarthquakeLoader()

    # Для демо используем синтетические данные
    # В реальности здесь будет загрузка из USGS API
    logger.info("Генерация синтетических данных для обучения...")

    # Генерация синтетических данных
    n_samples = 1000
    np.random.seed(42)

    # Признаки
    X = np.random.randn(n_samples, 21)  # 21 признак

    # Целевые переменные
    y_class = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    y_mortality = np.maximum(0, np.random.exponential(10, n_samples) * y_class)
    y_damage = np.log(np.random.exponential(100000, n_samples) + 1)
    y_buildings = np.maximum(0, np.random.exponential(50, n_samples))

    groups = np.random.randint(0, 20, n_samples)  # 20 районов

    # Обучение
    trainer = ModelTrainer()

    if args.cv:
        logger.info("Кросс-валидация...")
        metrics = trainer.train_with_cv(X, y_class, y_mortality, y_damage, y_buildings, groups)
        print(trainer.get_metrics_report())

    if args.final:
        logger.info("Финальное обучение...")
        trainer.train_final_models(X, y_class, y_mortality, y_damage, y_buildings)
        logger.info("Модели сохранены.")


def cmd_serve(args):
    """Команда serve: запуск API сервера."""
    import uvicorn

    logger.info("Запуск API сервера...")
    logger.info("Откройте браузер: http://localhost:8000/docs")

    uvicorn.run(
        "src.api.app:app",
        host=args.host or "0.0.0.0",
        port=args.port or 8000,
        reload=True,
    )


def cmd_test(args):
    """Команда test: запуск тестовых кейсов."""
    from src.prediction.predictor import EarthquakePredictor
    from src.etl.city_loader import DistrictLoader
    from src.etl.exposure import calculate_exposure

    predictor = EarthquakePredictor()
    predictor.load_models()

    district_loader = DistrictLoader()
    districts_df = district_loader.get_all_districts()

    # Тестовые кейсы из промпта
    test_cases = [
        {
            "name": "Слабое землетрясение (ночь)",
            "earthquake": {
                "datetime": "2026-01-15T02:00:00Z",
                "latitude": 43.25,
                "longitude": 76.92,
                "magnitude": 3.2,
                "depth": 10.0,
            },
        },
        {
            "name": "Умеренное (день)",
            "earthquake": {
                "datetime": "2026-01-15T14:00:00Z",
                "latitude": 43.25,
                "longitude": 76.92,
                "magnitude": 5.5,
                "depth": 15.0,
            },
        },
        {
            "name": "Сильное (день, Чэнду)",
            "earthquake": {
                "datetime": "2026-01-15T11:00:00Z",
                "latitude": 30.57,
                "longitude": 104.07,
                "magnitude": 6.8,
                "depth": 12.0,
            },
        },
        {
            "name": "Критическое (ночь, Алматы)",
            "earthquake": {
                "datetime": "2026-01-15T23:00:00Z",
                "latitude": 43.25,
                "longitude": 76.92,
                "magnitude": 7.5,
                "depth": 10.0,
            },
        },
    ]

    print("=" * 80)
    print("ТЕСТОВЫЕ КЕЙСЫ")
    print("=" * 80)

    for case in test_cases:
        print(f"\n{case['name']}:")
        print(f"  Магнитуда: {case['earthquake']['magnitude']}")

        exposure_df = calculate_exposure(case['earthquake'], districts_df)
        if exposure_df.empty:
            print("  Нет районов в радиусе влияния.")
            continue

        predictions = predictor.predict_all_districts(
            case['earthquake'], exposure_df
        )

        total_fatalities = sum(p['est_fatalities_mean'] for p in predictions)
        total_damage = sum(p['est_econ_loss_mean'] for p in predictions)

        print(f"  Ожидаемые жертвы: {total_fatalities:.0f}")
        print(f"  Ожидаемый ущерб: ${total_damage:,.0f}")


def main():
    parser = argparse.ArgumentParser(
        description="ML-прогнозирование последствий землетрясений"
    )
    subparsers = parser.add_subparsers(dest="command", help="Команда")

    # predict
    predict_parser = subparsers.add_parser("predict", help="Прогнозирование")
    predict_parser.add_argument("--magnitude", type=float, required=True, help="Магнитуда")
    predict_parser.add_argument("--latitude", type=float, required=True, help="Широта")
    predict_parser.add_argument("--longitude", type=float, required=True, help="Долгота")
    predict_parser.add_argument("--depth", type=float, default=10.0, help="Глубина (км)")
    predict_parser.set_defaults(func=cmd_predict)

    # train
    train_parser = subparsers.add_parser("train", help="Обучение моделей")
    train_parser.add_argument("--cv", action="store_true", help="Кросс-валидация")
    train_parser.add_argument("--final", action="store_true", help="Финальное обучение")
    train_parser.set_defaults(func=cmd_train)

    # serve
    serve_parser = subparsers.add_parser("serve", help="Запуск API сервера")
    serve_parser.add_argument("--host", default="0.0.0.0", help="Хост")
    serve_parser.add_argument("--port", type=int, default=8000, help="Порт")
    serve_parser.set_defaults(func=cmd_serve)

    # test
    test_parser = subparsers.add_parser("test", help="Тестовые кейсы")
    test_parser.set_defaults(func=cmd_test)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
