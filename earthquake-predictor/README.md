# ML-система прогнозирования последствий землетрясений

Система для прогнозирования последствий землетрясений для городов Алматы, Чэнду и Сиань. Использует реальные данные из USGS API и машинное обучение (XGBoost/LightGBM).

## Возможности

- **Прогнозирование жертв**: Оценка ожидаемого числа погибших с 95% доверительным интервалом
- **Прогнозирование ущерба**: Экономический ущерб в USD
- **Прогнозирование разрушений**: Число разрушенных зданий
- **Рекомендации ресурсов**: Спасательные команды, медицинские комплекты, палатки
- **Объяснимость**: SHAP значения для интерпретации прогнозов
- **Реальные данные**: USGS Earthquake Hazards Program API
- **REST API**: FastAPI с автоматической документацией (Swagger)

## Архитектура

```
earthquake-predictor/
├── src/
│   ├── config.py              # Конфигурация, параметры моделей
│   ├── etl/                   # Загрузка и обработка данных
│   │   ├── earthquake_loader.py   # USGS API
│   │   ├── city_loader.py         # Города и районы
│   │   ├── exposure.py            # Расчёт расстояний и MMI
│   │   ├── satellite.py           # Sentinel-1/2 API
│   │   └── social_media.py        # Twitter/Weibo API
│   ├── features/              # Feature engineering
│   │   └── feature_engineering.py
│   ├── models/                # ML модели
│   │   ├── mortality_classifier.py   # XGBoost
│   │   ├── mortality_regressor.py    # LightGBM
│   │   ├── damage_regressor.py       # XGBoost
│   │   ├── buildings_regressor.py    # LightGBM
│   │   └── ensemble.py               # Ансамбль для uncertainty
│   ├── training/              # Обучение и валидация
│   │   └── trainer.py
│   ├── prediction/            # Генерация прогнозов
│   │   └── predictor.py
│   ├── explainability/        # SHAP объяснения
│   │   └── shap_explainer.py
│   ├── resources/             # Расчёт ресурсов
│   │   └── calculator.py
│   └── api/                   # REST API
│       └── app.py
├── main.py                    # Точка входа CLI
├── requirements.txt
└── README.md
```

## Установка

```bash
# Создание виртуального окружения
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Установка зависимостей
pip install -r requirements.txt
```

## Использование

### 1. Прогнозирование (CLI)

```bash
# Прогноз для землетрясения в Алматы
python main.py predict --magnitude 5.8 --latitude 43.25 --longitude 76.92 --depth 15.0

# Прогноз для землетрясения в Чэнду
python main.py predict --magnitude 7.2 --latitude 30.70 --longitude 104.06 --depth 12.0
```

### 2. Тестовые кейсы

```bash
python main.py test
```

Запускает 4 тестовых сценария:
- Слабое землетрясение (ночь, Mw=3.2, Алматы)
- Умеренное (день, Mw=5.5, Алматы)
- Сильное (день, Mw=6.8, Чэнду)
- Критическое (ночь, Mw=7.5, Алматы)

### 3. Обучение моделей

```bash
# Кросс-валидация
python main.py train --cv

# Финальное обучение
python main.py train --final
```

### 4. Запуск API сервера

```bash
python main.py serve
```

Сервер запустится на http://localhost:8000

**API документация (Swagger):** http://localhost:8000/docs

#### Примеры запросов

**POST /predict**
```json
{
  "datetime": "2026-06-15T14:30:00Z",
  "latitude": 43.25,
  "longitude": 76.92,
  "magnitude": 5.8,
  "depth": 15.0,
  "city_filter": ["Almaty"],
  "include_satellite": false,
  "include_social": false
}
```

**GET /health**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "timestamp": "2026-04-09T12:00:00Z"
}
```

## Формулы

### Расчёт интенсивности MMI
```
est_MMI = 1.5 * log10(magnitude) - log10(distance_km + 1) + soil_factor
```

### Soil Factor
- soft_clay: 1.0
- alluvial: 0.8
- loess: 0.7
- rocky: 0.5

### Доверительный интервал
Ансамбль из 10 моделей LightGBM с бутстрапом. 95% CI = [2.5-перцентиль, 97.5-перцентиль].

## JSON-схема ответа

```json
{
  "district_id": 102,
  "district_name": "Almaly",
  "city_name": "Almaty",
  "est_fatalities_mean": 12.5,
  "est_fatalities_95ci": [3.0, 25.0],
  "est_econ_loss_mean": 1500000.0,
  "est_buildings_damaged_mean": 45.0,
  "confidence_scores": [0.85, 0.90, 0.92],
  "recommended_resources": {
    "rescue_teams": 3,
    "med_kits": 120,
    "tents": 40
  },
  "data_sources_used": ["NOAA/NCEI", "OpenStreetMap", "Sentinel-2"],
  "timestamp": "2026-04-09T12:00:00Z"
}
```

## Источники данных

- **USGS Earthquake Hazards Program**: https://earthquake.usgs.gov/
- **OpenStreetMap**: https://www.openstreetmap.org/
- **Sentinel Hub** (опционально): https://www.sentinel-hub.com/
- **Twitter API v2** (опционально): https://developer.twitter.com/
- **Weibo API** (опционально): https://open.weibo.com/

## Параметры моделей

### Mortality Classifier (XGBoost)
- n_estimators: 100
- max_depth: 6
- learning_rate: 0.1
- scale_pos_weight: 10

### Mortality Regressor (LightGBM)
- num_leaves: 31
- learning_rate: 0.05
- n_estimators: 200
- max_depth: 6

### Damage Regressor (XGBoost)
- max_depth: 6
- eta: 0.1
- n_estimators: 200

### Buildings Regressor (LightGBM)
- num_leaves: 31
- learning_rate: 0.05
- n_estimators: 200
- max_depth: 6

## Валидация

- **Метод**: GroupKFold по районам (5 фолдов)
- **Метрики классификации**: Accuracy, Precision, Recall, F1, ROC-AUC
- **Метрики регрессии**: MAE, RMSE, R²

## Алерты

Система генерирует предупреждения при:
- Ожидаемые жертвы > 10
- Ожидаемый ущерб > $1,000,000

## Безопасность

- Анонимизация данных из соцсетей
- Использование только публичных API
- Логирование всех запросов

## Лицензия

MIT

## Автор

Разработано с использованием AI
