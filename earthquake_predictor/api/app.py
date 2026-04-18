"""
FastAPI backend для системы прогнозирования землетрясений.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
import logging
import json
from datetime import datetime
from pathlib import Path

from database.database import Database
from database.init_db import init_database
from etl.build_features import build_features_for_prediction
from ml.inference import InferenceEngine
from utils.config import CITIES, DISTRICTS, LOGS_DIR
from utils.config import BASE_DIR

TEMPLATES_DIR = BASE_DIR / "templates"

# Логирование
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

# FastAPI приложение
app = FastAPI(
    title="Earthquake Consequences Predictor",
    description="Система прогнозирования последствий землетрясений для Алматы и Чэнду",
    version="2.0.0",
)

# Инициализация
db = Database()
inference = InferenceEngine()


# Pydantic схемы
class EarthquakeInput(BaseModel):
    """Входные данные землетрясения."""
    latitude: float = Field(..., ge=-90, le=90, description="Широта эпицентра")
    longitude: float = Field(..., ge=-180, le=180, description="Долгота эпицентра")
    magnitude: float = Field(..., gt=0, le=10, description="Магнитуда (Mw)")
    depth_km: float = Field(..., gt=0, le=700, description="Глубина очага (км)")
    city_filter: Optional[str] = Field(None, description="Фильтр по городу (almaty/chengdu)")


class DistrictPrediction(BaseModel):
    district_id: int
    district_name: str
    city_name: str
    est_fatalities: float
    est_fatalities_95ci: Optional[List[float]] = None
    est_economic_loss: float
    est_buildings_damaged: float
    confidence_score: float
    risk_level: str = "unknown"
    risk_rank: int = 1
    recommended_resources: Dict[str, int]
    explanation: str
    top_features: List[Dict] = []
    data_sources_used: List[str] = []
    uncertainty_method: str = "heuristic_range"
    timestamp: str


class CitySummary(BaseModel):
    city_name: str
    total_expected_fatalities: float
    total_expected_economic_loss: float
    total_expected_damaged_buildings: float
    n_districts_affected: int
    max_risk_level: str
    top_3_priority_districts: List[Dict]
    alert_level: str  # low, medium, high, critical


class PredictionResponse(BaseModel):
    earthquake: Dict
    predictions: List[DistrictPrediction]
    city_summaries: List[CitySummary] = []
    summary: str
    alerts: List[str] = []
    alert_level: str = "low"


# Эндпоинты
@app.on_event("startup")
async def startup():
    """Инициализация при запуске."""
    logger.info("Инициализация БД...")
    init_database()
    logger.info("Загрузка ML моделей...")
    inference.load_models()
    if inference.models_loaded:
        logger.info("ML модели загружены")
    else:
        logger.warning("ML модели не найдены, будет использоваться heuristic fallback")
    logger.info("Система готова")


@app.get("/")
async def root():
    """Корневая страница — красивый веб-интерфейс."""
    return FileResponse(TEMPLATES_DIR / "index.html")


@app.get("/health")
async def health():
    """Проверка здоровья."""
    return {
        "status": "healthy",
        "models_loaded": inference.models_loaded,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(earthquake: EarthquakeInput):
    """
    Прогноз последствий землетрясения по районам.
    """
    try:
        earthquake_data = {
            "event_id": f"pred_{int(datetime.utcnow().timestamp())}",
            "source": "api",
            "time_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "latitude": earthquake.latitude,
            "longitude": earthquake.longitude,
            "depth_km": earthquake.depth_km,
            "magnitude": earthquake.magnitude,
            "place": f"API prediction request",
            "status": "reviewed",
        }

        # Получение районов
        if earthquake.city_filter:
            city_id = CITIES.get(earthquake.city_filter, {}).get("city_id")
            if not city_id:
                raise HTTPException(400, f"Город {earthquake.city_filter} не найден")
            districts = db.get_districts_by_city(city_id)
        else:
            districts = db.get_all_districts()

        if not districts:
            raise HTTPException(400, "Нет районов в БД")

        # Формирование признаков (включает district_name и city_name)
        features = build_features_for_prediction(earthquake_data, districts)

        if not features:
            raise HTTPException(400, "Нет районов в радиусе влияния")

        # Прогноз
        predictions = inference.predict(features)

        # Добавляем risk_rank
        for i, p in enumerate(predictions):
            p["risk_rank"] = i + 1

        # Summary и alerts
        summary = _generate_summary(earthquake_data, predictions)
        alerts = _generate_alerts(predictions)

        # City summaries
        city_summaries = _generate_city_summaries(predictions)

        # Overall alert level
        alert_level = _compute_overall_alert_level(predictions)

        # Логирование
        _log_prediction(earthquake_data, predictions)

        return PredictionResponse(
            earthquake=earthquake_data,
            predictions=predictions,
            city_summaries=city_summaries,
            summary=summary,
            alerts=alerts,
            alert_level=alert_level,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.post("/retrain")
async def retrain(background_tasks: BackgroundTasks):
    """Переобучение моделей."""
    background_tasks.add_task(_run_retraining)
    return {"status": "retraining_started"}


def _run_retraining():
    """Фоновое переобучение: полный ETL + train pipeline."""
    import numpy as np
    from ml.train_models import EarthquakeMLModels
    from ml.preprocessing import prepare_features, add_real_targets, PreprocessingPipeline
    from etl.build_features import run_etl
    from etl.extract import ETLExtract

    logger.info("=== Переобучение запущено ===")

    # ETL
    features = run_etl(years=10, min_magnitude=4.0)
    if not features:
        logger.error("Нет данных для переобучения")
        return

    extract = ETLExtract()
    impacts = extract.extract_impacts()
    features = add_real_targets(features, impacts)

    # Подготовка
    df = prepare_features(features)
    y_fc = (df["target_fatalities"].values > 0).astype(np.int32)
    y_fr = df["target_fatalities"].values.astype(np.float32)
    y_el = df["target_economic_loss"].values.astype(np.float32)
    y_bd = df["target_buildings_damaged"].values.astype(np.float32)

    # Split
    from sklearn.model_selection import train_test_split
    from utils.config import TEST_SIZE, RANDOM_STATE
    splits = train_test_split(df, y_fc, y_fr, y_el, y_bd, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    df_train, df_test, y_fc_train, y_fc_test, y_fr_train, y_fr_test, y_el_train, y_el_test, y_bd_train, y_bd_test = splits

    # Preprocessing
    preprocessor = PreprocessingPipeline()
    X_train = preprocessor.fit_transform(df_train)
    X_test = preprocessor.transform(df_test)

    # Train
    models = EarthquakeMLModels()
    models.train_all(X_train, y_fc_train, y_fr_train, y_el_train, y_bd_train,
                     X_test, y_fc_test, y_fr_test, y_el_test, y_bd_test)

    # Reload models in inference engine
    inference.load_models()

    logger.info("=== Переобучение завершено ===")


@app.get("/metrics")
async def get_metrics():
    """Метрики моделей."""
    import json
    registry_path = MODELS_DIR / "model_registry.json" if 'MODELS_DIR' in dir() else None
    if not registry_path:
        from utils.config import MODELS_DIR
        registry_path = MODELS_DIR / "model_registry.json"
    
    registry = {}
    if registry_path.exists():
        with open(registry_path, "r") as f:
            registry = json.load(f)
    
    return {
        "models_loaded": inference.models_loaded,
        "model_version": registry.get("version", "unknown"),
        "metrics": inference.models.metrics if inference.models else {},
        "registry": registry,
    }


@app.get("/models")
async def get_models_info():
    """Информация о моделях и version."""
    import json
    from utils.config import MODELS_DIR
    
    registry_path = MODELS_DIR / "model_registry.json"
    if registry_path.exists():
        with open(registry_path, "r") as f:
            registry = json.load(f)
        return registry
    return {"status": "no models registered"}


@app.get("/cities")
async def get_cities():
    """Список городов."""
    return {"cities": list(CITIES.keys()), "details": CITIES}


@app.get("/districts")
async def get_districts(city_filter: Optional[str] = None):
    """Список районов."""
    if city_filter:
        city_id = CITIES.get(city_filter, {}).get("city_id")
        if city_id:
            districts = db.get_districts_by_city(city_id)
            return {"city": city_filter, "districts": districts}
    districts = db.get_all_districts()
    return {"districts": districts}


# Вспомогательные функции
def _generate_summary(earthquake: Dict, predictions: List[Dict]) -> str:
    """Генерация текстового резюме."""
    mag = earthquake["magnitude"]
    total_fatalities = sum(p["est_fatalities"] for p in predictions)
    total_loss = sum(p["est_economic_loss"] for p in predictions)
    total_buildings = sum(p["est_buildings_damaged"] for p in predictions)

    summary = f"Землетрясение Mw {mag}. Районов затронуто: {len(predictions)}.\n"
    summary += f"Ожидаемые жертвы: ~{total_fatalities:.0f}. "
    summary += f"Ущерб: ${total_loss:,.0f}. "
    summary += f"Разрушенные здания: ~{total_buildings:.0f}."

    if predictions:
        worst = predictions[0]
        if worst["est_fatalities"] > 0:
            summary += f"\nНаибольший риск: {worst.get('district_name','?')} ({worst.get('city_name','?')})."
            summary += f"\nRisk level: {worst.get('risk_level','unknown')}."
        ci = worst.get("est_fatalities_95ci")
        if ci:
            summary += f"\n95% ДИ: [{ci[0]:.0f}, {ci[1]:.0f}]."

        # Top 3
        top3 = predictions[:3]
        if any(p["est_fatalities"] > 0 for p in top3):
            summary += "\nТоп-3 наиболее пострадавших:"
            for i, p in enumerate(top3[:3], 1):
                if p["est_fatalities"] > 0:
                    summary += f"\n  {i}. {p.get('district_name','?')} — {p['est_fatalities']:.0f} жертв"

    return summary


def _generate_alerts(predictions: List[Dict]) -> List[str]:
    """Генерация алертов."""
    alerts = []
    for p in predictions:
        if p["est_fatalities"] > 10:
            alerts.append(f"ВЫСОКИЕ ЖЕРТВЫ: {p['district_name']} — {p['est_fatalities']:.0f}")
        if p["est_economic_loss"] > 1_000_000:
            alerts.append(f"КРУПНЫЙ УЩЕРБ: {p['district_name']} — ${p['est_economic_loss']:,.0f}")
    return alerts


def _log_prediction(earthquake: Dict, predictions: List[Dict]):
    """Логирование прогноза."""
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "earthquake": earthquake,
        "n_districts": len(predictions),
        "total_fatalities": sum(p["est_fatalities"] for p in predictions),
    }
    log_file = LOGS_DIR / "predictions.jsonl"
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def _generate_city_summaries(predictions: List[Dict]) -> List[Dict]:
    """Генерация summary по городам."""
    cities = {}
    for p in predictions:
        city = p.get("city_name", "Unknown")
        if city not in cities:
            cities[city] = {
                "city_name": city,
                "total_expected_fatalities": 0,
                "total_expected_economic_loss": 0,
                "total_expected_damaged_buildings": 0,
                "n_districts_affected": 0,
                "max_risk_level": "low",
                "top_3_priority_districts": [],
                "alert_level": "low",
            }
        c = cities[city]
        c["total_expected_fatalities"] += p["est_fatalities"]
        c["total_expected_economic_loss"] += p["est_economic_loss"]
        c["total_expected_damaged_buildings"] += p["est_buildings_damaged"]
        if p["est_fatalities"] > 0:
            c["n_districts_affected"] += 1
        if p["risk_level"] in ("critical", "high"):
            c["max_risk_level"] = "critical" if p["risk_level"] == "critical" else c["max_risk_level"]
        elif p["risk_level"] == "high" and c["max_risk_level"] not in ("critical",):
            c["max_risk_level"] = "high"

    # Top 3 для каждого города
    for city, c in cities.items():
        city_preds = [p for p in predictions if p.get("city_name") == city]
        city_preds.sort(key=lambda x: x["est_fatalities"], reverse=True)
        c["top_3_priority_districts"] = [
            {
                "district_name": p["district_name"],
                "est_fatalities": round(p["est_fatalities"], 0),
                "risk_level": p["risk_level"],
            }
            for p in city_preds[:3]
        ]
        c["total_expected_fatalities"] = round(c["total_expected_fatalities"], 0)
        c["total_expected_economic_loss"] = round(c["total_expected_economic_loss"], 0)
        c["total_expected_damaged_buildings"] = round(c["total_expected_damaged_buildings"], 0)
        c["alert_level"] = _compute_overall_alert_level(city_preds)

    return list(cities.values())


def _compute_overall_alert_level(predictions: List[Dict]) -> str:
    """Определение общего уровня алерта."""
    total_fatalities = sum(p["est_fatalities"] for p in predictions)
    total_loss = sum(p["est_economic_loss"] for p in predictions)

    if total_fatalities > 100 or total_loss > 1_000_000_000:
        return "critical"
    elif total_fatalities > 10 or total_loss > 100_000_000:
        return "high"
    elif total_fatalities > 0 or total_loss > 1_000_000:
        return "medium"
    return "low"


def _run_retraining():
    """Фоновое переобучение."""
    logger.info("Переобучение запущено...")
    # TODO: полный ETL + train pipeline
    logger.info("Переобучение завершено")
