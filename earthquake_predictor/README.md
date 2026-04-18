# 🌍 Earthquake Consequences Predictor

**Система прогнозирования последствий землетрясений для Алматы и Чэнду по районам**

---

## 📋 Оглавление
- [Возможности](#возможности)
- [Архитектура](#архитектура)
- [Источники данных](#источники-данных)
- [Установка](#установка)
- [Запуск](#запуск)
- [API](#api)
- [Пример JSON-ответа](#пример-json-ответа)
- [Ограничения](#ограничения)

---

## ✨ Возможности

✅ **Реальные данные** из USGS, NOAA, OpenStreetMap  
✅ **Прогноз по районам** каждого города (Алматы: 7 районов, Чэнду: 6 районов)  
✅ **3 целевые переменные**: жертвы, экономический ущерб, разрушенные здания  
✅ **ML модели**: XGBoost + LightGBM (классификация + регрессия)  
✅ **Красивый веб-интерфейс** с тёмной темой и анимациями  
✅ **REST API** с автоматической документацией (Swagger)  
✅ **Рекомендации ресурсов**: спасательные команды, медицинские kits, укрытия  
✅ **Объяснимость**: каждый прогноз сопровождается объяснением  
✅ **SQLite + PostGIS-ready** архитектура  

---

## 🏗 Архитектура

```
earthquake_predictor/
├── data_sources/          # Источники данных
│   ├── usgs_client.py     # USGS Earthquake Catalog (реальный API)
│   ├── noaa_client.py     # NOAA NCEI Significant Earthquakes
│   ├── osm_loader.py      # OpenStreetMap здания
│   ├── emdat_loader.py    # EM-DAT (MVP proxy)
│   ├── gadm_loader.py     # GADM границы (MVP proxy)
│   └── worldpop_loader.py # WorldPop население (MVP proxy)
├── database/              # База данных
│   ├── schema.sql         # SQL схема (8 таблиц)
│   ├── database.py        # SQLite подключение
│   ├── init_db.py         # Инициализация БД
│   └── models.py          # SQLAlchemy модели
├── etl/                   # ETL Pipeline
│   ├── extract.py         # Извлечение из источников
│   ├── transform.py       # Трансформация, spatial join
│   ├── load.py            # Загрузка в БД
│   └── build_features.py  # Полный pipeline
├── ml/                    # Machine Learning
│   ├── preprocessing.py   # Предобработка данных
│   ├── train_models.py    # Обучение 4 моделей
│   └── inference.py       # Генерация прогнозов
├── api/                   # REST API
│   └── app.py             # FastAPI + веб-интерфейс
├── utils/                 # Утилиты
│   ├── config.py          # Конфигурация
│   ├── geo.py             # Гео-функции
│   └── logging_utils.py   # Логирование
├── templates/             # Веб-интерфейс
│   └── index.html         # Красивый UI
├── tests/                 # Тесты
├── run.py                 # Главный файл запуска
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📡 Источники данных

| Источник | URL | Использование |
|----------|-----|---------------|
| **USGS** | https://earthquake.usgs.gov/ | События землетрясений (реальный API) |
| **NOAA NCEI** | https://www.ncei.noaa.gov/ | Historical impacts (реальный API + fallback) |
| **OpenStreetMap** | https://www.openstreetmap.org/ | Здания через Overpass API |
| **EM-DAT** | https://public.emdat.be/ | Impact данные (MVP: proxy) |
| **GADM** | https://gadm.org/ | Административные границы (MVP: proxy) |
| **WorldPop** | https://www.worldpop.org/ | Население (MVP: proxy) |

---

## 🚀 Установка

```bash
cd C:\Users\rejep\Downloads\bot\jan1\earthquake_predictor

# Виртуальное окружение
python -m venv venv
venv\Scripts\activate

# Зависимости
pip install -r requirements.txt

# .env файл
copy .env.example .env
```

---

## ▶️ Запуск

### 1. Инициализация БД
```bash
python run.py init
```

### 2. Запуск веб-интерфейса
```bash
python run.py serve
```
Откройте **http://localhost:8000** — красивый интерфейс с тёмной темой!

### 3. Обучение моделей
```bash
python run.py train
```

### 4. Прогноз через CLI
```bash
python run.py predict --latitude 43.25 --longitude 76.92 --magnitude 5.5 --depth 15
```

---

## 🔌 API Endpoints

| Method | Endpoint | Описание |
|--------|----------|----------|
| GET | `/` | Веб-интерфейс |
| GET | `/health` | Проверка здоровья |
| POST | `/predict` | Прогноз последствий |
| POST | `/retrain` | Переобучение моделей |
| GET | `/metrics` | Метрики моделей |
| GET | `/cities` | Список городов |
| GET | `/districts` | Список районов |
| GET | `/docs` | Swagger документация |

### Пример запроса POST /predict

```json
{
  "latitude": 43.25,
  "longitude": 76.92,
  "magnitude": 5.5,
  "depth_km": 15,
  "city_filter": "almaty"
}
```

---

## 📄 Пример JSON-ответа

```json
{
  "earthquake": {
    "event_id": "pred_1234567890",
    "latitude": 43.25,
    "longitude": 76.92,
    "magnitude": 5.5,
    "depth_km": 15
  },
  "predictions": [
    {
      "district_id": 2,
      "district_name": "Almaly",
      "city_name": "Almaty",
      "est_fatalities": 12.5,
      "est_economic_loss": 1500000.0,
      "est_buildings_damaged": 45.0,
      "confidence_score": 0.78,
      "recommended_resources": {
        "rescue_teams": 3,
        "medical_kits": 120,
        "temporary_shelters": 40
      },
      "explanation": "Интенсивность: 5.2 | Расстояние: 3 км | Уязвимость: 0.60 | Умеренный риск",
      "timestamp": "2026-04-09T16:00:00+00:00"
    }
  ],
  "summary": "Землетрясение Mw 5.5. Районов затронуто: 7...",
  "alerts": ["ВЫСОКИЕ ЖЕРТВЫ: Almaly — 13"]
}
```

---

## ⚠️ Ограничения

| Компонент | Статус | Примечание |
|-----------|--------|------------|
| USGS API | ✅ Реальный | Загрузка реальных землетрясений |
| NOAA API | ✅ Реальный + Fallback | Historical impacts |
| OSM Buildings | ✅ Реальный | Через Overpass API |
| EM-DAT | ⚠️ MVP Proxy | API требует регистрации |
| GADM | ⚠️ MVP Proxy | Границы из config |
| WorldPop | ⚠️ MVP Proxy | Население из config |
| Sentinel | 🔜 Опционально | Не реализовано в MVP |
| ML Models | ✅ Реальный | XGBoost + LightGBM |

---

## 📊 Реализовано полностью

- ✅ ETL pipeline с реальными источниками
- ✅ База данных (SQLite, готово для PostgreSQL/PostGIS)
- ✅ Feature engineering (spatial join, interaction features)
- ✅ 4 ML модели (classifier + 3 regressors)
- ✅ Inference engine с heuristic fallback
- ✅ REST API (FastAPI)
- ✅ Красивый веб-интерфейс
- ✅ JSON формат ответа по спецификации
- ✅ Resource recommender
- ✅ Explanation для каждого прогноза

---

**Источники данных**: [USGS](https://earthquake.usgs.gov/), [NOAA](https://www.ncei.noaa.gov/), [OpenStreetMap](https://www.openstreetmap.org/)  
**Версия**: 2.0.0 | **Города**: Алматы 🇰🇿, Чэнду 🇨🇳
