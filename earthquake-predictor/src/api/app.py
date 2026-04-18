"""
FastAPI приложение для ML-прогнозирования последствий землетрясений.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Dict, List, Optional
from datetime import datetime
import logging
import json
from pathlib import Path

from src.prediction.predictor import EarthquakePredictor
from src.etl.city_loader import DistrictLoader
from src.etl.exposure import calculate_exposure
from src.features.feature_engineering import prepare_features
from src.explainability.shap_explainer import SHAPExplainer, get_feature_names
from src.config import CITIES, LOGS_DIR

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Создание FastAPI приложения
app = FastAPI(
    title="Earthquake Consequences Predictor",
    description="ML-система для прогнозирования последствий землетрясений (Алматы + Чэнду + Сиань)",
    version="1.0.0",
)

# Инициализация
predictor = EarthquakePredictor()
district_loader = DistrictLoader()

# Логирование запросов
LOG_FILE = LOGS_DIR / "predictions_log.jsonl"


# Pydantic модели для запросов
class EarthquakeRequest(BaseModel):
    """Запрос на прогнозирование."""
    datetime: str = Field(..., description="ISO 8601 datetime (UTC)")
    latitude: float = Field(..., ge=-90, le=90, description="Широта эпицентра")
    longitude: float = Field(..., ge=-180, le=180, description="Долгота эпицентра")
    magnitude: float = Field(..., gt=0, le=10, description="Магнитуда")
    depth: float = Field(..., gt=0, le=700, description="Глубина (км)")
    city_filter: Optional[List[str]] = Field(
        None, description="Фильтр по городам (Almaty, Chengdu, Xian)"
    )
    include_satellite: bool = Field(False, description="Включить спутниковые данные")
    include_social: bool = Field(False, description="Включить соцсети")


class DistrictPrediction(BaseModel):
    """Прогноз для одного района."""
    district_id: int
    district_name: str
    city_name: str
    est_fatalities_mean: float
    est_fatalities_95ci: List[float]
    est_econ_loss_mean: float
    est_buildings_damaged_mean: float
    confidence_scores: List[float]
    recommended_resources: Dict[str, int]
    data_sources_used: List[str]
    timestamp: str


class PredictionResponse(BaseModel):
    """Ответ с прогнозами."""
    earthquake: Dict
    predictions: List[DistrictPrediction]
    summary: str
    alerts: List[str]


# Эндпоинты
@app.on_event("startup")
async def startup_event():
    """Загрузка моделей при запуске."""
    logger.info("Загрузка моделей...")
    predictor.load_models()
    logger.info("Приложение готово")


@app.get("/")
async def root():
    """Корневой эндпоинт."""
    return {
        "message": "Earthquake Consequences Predictor API",
        "version": "1.0.0",
        "status": "ready",
    }


@app.get("/health")
async def health_check():
    """Проверка здоровья."""
    return {
        "status": "healthy",
        "models_loaded": predictor.models_loaded,
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: EarthquakeRequest):
    """
    Прогнозирование последствий землетрясения.

    Принимает данные о землетрясении и возвращает прогнозы по всем районам.
    """
    try:
        earthquake_data = {
            "datetime": request.datetime,
            "latitude": request.latitude,
            "longitude": request.longitude,
            "magnitude": request.magnitude,
            "depth": request.depth,
        }

        # Определение районов
        if request.city_filter:
            districts_df = district_loader.get_districts_for_cities(
                request.city_filter
            )
        else:
            districts_df = district_loader.get_all_districts()

        # Расчёт exposure
        exposure_df = calculate_exposure(earthquake_data, districts_df)

        if exposure_df.empty:
            raise HTTPException(
                status_code=400,
                detail="Нет районов в радиусе влияния землетрясения",
            )

        # Спутниковые и соцмедиа признаки
        satellite_features = None
        social_features = None

        if request.include_satellite:
            from src.etl.satellite import get_satellite_features
            satellite_features = get_satellite_features(
                request.latitude, request.longitude, request.datetime
            )

        if request.include_social:
            from src.etl.social_media import get_social_media_features
            social_features = get_social_media_features(
                request.latitude, request.longitude, request.datetime
            )

        # Прогнозирование
        predictions = predictor.predict_all_districts(
            earthquake_data,
            exposure_df,
            satellite_features,
            social_features,
        )

        # Генерация резюме
        summary = generate_summary(earthquake_data, predictions)

        # Проверка алертов
        alerts = generate_alerts(predictions)

        # Логирование
        log_prediction(request.dict(), predictions)

        return PredictionResponse(
            earthquake=earthquake_data,
            predictions=predictions,
            summary=summary,
            alerts=alerts,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка при прогнозировании: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/single")
async def predict_single(request: EarthquakeRequest):
    """
    Прогноз для одного района (упрощённый).
    """
    try:
        earthquake_data = {
            "datetime": request.datetime,
            "latitude": request.latitude,
            "longitude": request.longitude,
            "magnitude": request.magnitude,
            "depth": request.depth,
        }

        # Берём ближайший район
        districts_df = district_loader.get_all_districts()
        exposure_df = calculate_exposure(earthquake_data, districts_df)

        if exposure_df.empty:
            raise HTTPException(
                status_code=400,
                detail="Нет районов в радиусе влияния",
            )

        # Первый район (ближайший)
        nearest_district = exposure_df.iloc[0]
        district_data = {
            "id": int(nearest_district["district_id"]),
            "name": nearest_district["district_name"],
            "city_name": nearest_district["city_name"],
            "latitude": earthquake_data["latitude"],
            "longitude": earthquake_data["longitude"],
            "population": int(nearest_district["population"]),
            "building_count": int(nearest_district["building_count"]),
            "soil_type": nearest_district["soil_type"],
        }

        prediction = predictor.predict_district(
            earthquake_data, district_data
        )

        return prediction

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ошибка: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cities")
async def get_cities():
    """Получить список городов."""
    return {"cities": list(CITIES.keys())}


@app.get("/districts/{city_name}")
async def get_districts(city_name: str):
    """Получить районы города."""
    districts_df = district_loader.get_districts_by_city(city_name)
    if districts_df.empty:
        raise HTTPException(status_code=404, detail=f"Город {city_name} не найден")

    return {"districts": districts_df.to_dict(orient="records")}


@app.get("/explain/{district_id}")
async def explain(district_id: int, top_n: int = 5):
    """
    SHAP объяснение для конкретного района.
    """
    try:
        # Это заглушка - для реального объяснения нужны признаки
        return {
            "district_id": district_id,
            "message": "SHAP объяснение требует исторических данных",
            "note": "Функционал в разработке",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Вспомогательные функции
def generate_summary(earthquake_data: Dict, predictions: List[Dict]) -> str:
    """
    Генерация текстового резюме на русском.

    Args:
        earthquake_data: Данные о землетрясении
        predictions: Список прогнозов

    Returns:
        Текстовое резюме
    """
    mag = earthquake_data["magnitude"]
    depth = earthquake_data["depth"]
    lat = earthquake_data["latitude"]
    lon = earthquake_data["longitude"]

    total_fatalities = sum(p["est_fatalities_mean"] for p in predictions)
    total_damage = sum(p["est_econ_loss_mean"] for p in predictions)
    total_buildings = sum(p["est_buildings_damaged_mean"] for p in predictions)

    # Наихудший район
    worst = predictions[0] if predictions else None

    summary = f"Землетрясение магнитудой {mag}, глубина {depth} км.\n"
    summary += f"Координаты: {lat}, {lon}\n"
    summary += f"Затронуто районов: {len(predictions)}\n\n"

    if total_fatalities > 0:
        summary += f"Ожидаемое число погибших: ~{total_fatalities:.0f}\n"
    else:
        summary += "Ожидаемое число погибших: 0 (минимальный риск)\n"

    if total_damage > 0:
        summary += f"Ожидаемый экономический ущерб: ~${total_damage:,.0f}\n"
    else:
        summary += "Ожидаемый экономический ущерб: минимальный\n"

    if total_buildings > 0:
        summary += f"Ожидаемое число разрушенных зданий: ~{total_buildings:.0f}\n"

    if worst and worst["est_fatalities_mean"] > 0:
        summary += f"\nНаиболее пострадавший район: {worst['district_name']} ({worst['city_name']})"

    return summary


def generate_alerts(predictions: List[Dict]) -> List[str]:
    """
    Генерация алертов.

    Args:
        predictions: Список прогнозов

    Returns:
        Список алертов
    """
    alerts = []

    for pred in predictions:
        if pred["est_fatalities_mean"] > 10:
            alerts.append(
                f"ВНИМАНИЕ: {pred['city_name']}/{pred['district_name']} - "
                f"ожидаемые жертвы: {pred['est_fatalities_mean']:.0f}"
            )

        if pred["est_econ_loss_mean"] > 1_000_000:
            alerts.append(
                f"ВНИМАНИЕ: {pred['city_name']}/{pred['district_name']} - "
                f"ожидаемый ущерб: ${pred['est_econ_loss_mean']:,.0f}"
            )

    return alerts


def log_prediction(request_data: Dict, predictions: List[Dict]):
    """
    Логирование запроса и ответа.

    Args:
        request_data: Данные запроса
        predictions: Список прогнозов
    """
    try:
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "request": request_data,
            "n_predictions": len(predictions),
            "total_fatalities": sum(
                p["est_fatalities_mean"] for p in predictions
            ),
        }

        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    except Exception as e:
        logger.error(f"Ошибка логирования: {e}")
