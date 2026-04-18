"""
Ты — senior Python developer, ML engineer, data engineer и GIS-разработчик.  
Твоя задача — спроектировать и реализовать с нуля рабочую систему:

“Development of a system for predicting the potential consequences of earthquakes using machine learning methods”

Система должна работать для двух городов:
1. Алматы (Казахстан)
2. Чэнду (Китай)

Система должна прогнозировать последствия землетрясений **по районам города**, а не только по городу в целом.

========================
ГЛАВНАЯ ЦЕЛЬ СИСТЕМЫ
========================

Система должна:
1. собирать данные о землетрясениях и связанных факторах из открытых источников;
2. загружать данные в единую базу данных;
3. очищать, унифицировать и предобрабатывать данные;
4. делить каждый город на районы;
5. формировать признаки на уровне “событие + район”;
6. обучать ML-модели;
7. прогнозировать 3 целевые переменные:
   - fatalities
   - economic_loss
   - buildings_damaged
8. выдавать результат по каждому району;
9. формировать структурированный JSON-ответ;
10. быть расширяемой на новые города и страны.

========================
ИСТОЧНИКИ ДАННЫХ
========================

Используй только открытые и реально доступные источники.

Обязательные источники:
1. USGS Earthquake Catalog / ComCat
   - для событий землетрясений
   - поля: event_id, time, latitude, longitude, depth, magnitude, place, updated

2. NOAA NCEI Significant Earthquake Database
   - для последствий: deaths, injuries, houses damaged, houses destroyed, damage estimates
   - использовать как исторический источник для обучения target-переменных

3. EM-DAT
   - как дополнительный источник impact-данных
   - использовать осторожно, так как данные чаще на уровне страны

4. GADM
   - для административных границ районов Алматы и Чэнду

5. WorldPop
   - для населения и плотности населения по районам

6. OpenStreetMap
   - для зданий, инфраструктуры, дорог, объектов городской среды

Дополнительно, если получится:
7. Overture / Open Buildings / другой открытый building layer
8. terrain / elevation / slope / site condition proxies
9. Sentinel integration как опциональный модуль, но не делай ее обязательной для MVP

Не выдумывай закрытые источники.
Если данных нет, используй proxy-подход и явно отмечай это в коде и документации.

========================
КОНЦЕПЦИЯ ДАННЫХ
========================

Город должен быть разделен по районам.

Для каждого района нужно учитывать:
- population_total
- population_density
- building_count
- building_density
- built_up_area
- critical_facilities_count
- soil/site condition proxy
- terrain/elevation/slope proxy
- district vulnerability proxy
- distance_to_epicenter
- estimated shaking intensity

Важно:
нужно учитывать, что разные районы города имеют разную уязвимость:
- где-то выше плотность населения
- где-то более старая застройка
- где-то больше плотность зданий
- где-то хуже условия грунта
- где-то выше концентрация критической инфраструктуры

Система должна строить dataset не на уровне “событие → город”, а на уровне:
“earthquake event + district”

То есть единица анализа:
1 событие × 1 район

========================
ЦЕЛЕВЫЕ ПЕРЕМЕННЫЕ
========================

Система должна поддерживать 3 target-переменные:
1. fatalities
2. economic_loss
3. buildings_damaged

Если по районам target-данные недоступны напрямую, допускается:
- использовать event-level targets,
- строить районные proxy-распределения,
- либо обучать event-level модель и затем распределять прогноз по районам через exposure/vulnerability features.

Но это должно быть явно и честно реализовано и описано.

========================
ЧТО НУЖНО РЕАЛИЗОВАТЬ
========================

Нужно написать **полный рабочий код проекта**, а не только концепт.

Сделай полноценную структуру проекта.

Обязательные модули:

1. data_sources/
   - usgs_client.py
   - noaa_client.py
   - emdat_loader.py
   - gadm_loader.py
   - worldpop_loader.py
   - osm_loader.py

2. database/
   - models.py
   - database.py
   - schema.sql
   - init_db.py

3. etl/
   - extract.py
   - transform.py
   - load.py
   - build_features.py
   - spatial_join.py

4. ml/
   - preprocessing.py
   - feature_selection.py
   - train_fatalities.py
   - train_economic_loss.py
   - train_buildings_damaged.py
   - evaluate.py
   - inference.py

5. api/
   - app.py
   - schemas.py
   - routes.py

6. utils/
   - geo.py
   - logging_utils.py
   - config.py
   - validators.py

7. reports/
   - json_formatter.py
   - resource_recommender.py
   - explainability.py

8. tests/
   - test_etl.py
   - test_features.py
   - test_models.py
   - test_api.py

========================
БАЗА ДАННЫХ
========================

Используй PostgreSQL + PostGIS, если возможно.
Если нет — SQLite для MVP, но архитектура должна быть готова для PostgreSQL/PostGIS.

Нужны таблицы:

1. cities
- city_id
- city_name
- country

2. districts
- district_id
- city_id
- district_name
- geometry
- area_km2
- centroid_lat
- centroid_lon

3. earthquakes
- event_id
- source
- time_utc
- latitude
- longitude
- depth_km
- magnitude
- place
- status
- updated_at

4. earthquake_impacts
- impact_id
- event_id
- source
- total_deaths
- total_injured
- houses_damaged
- houses_destroyed
- economic_loss_usd
- notes

5. district_population
- district_id
- year
- population_total
- population_density

6. district_buildings
- district_id
- year
- building_count
- building_density
- built_up_area
- residential_ratio
- critical_facilities_count

7. district_site_conditions
- district_id
- year
- soil_type
- vs30_proxy
- elevation_mean
- slope_mean
- site_risk_score

8. event_district_features
- row_id
- event_id
- district_id
- distance_to_epicenter_km
- estimated_intensity
- population_total
- population_density
- building_count
- building_density
- built_up_area
- critical_facilities_count
- soil_type
- vs30_proxy
- slope_mean
- site_risk_score
- vulnerability_score
- target_fatalities
- target_economic_loss
- target_buildings_damaged

========================
ЛОГИКА ФИЧЕЙ
========================

Реализуй признаки:

A. Сейсмические:
- magnitude
- depth_km
- epicenter_lat
- epicenter_lon

B. Пространственные:
- distance_to_epicenter_km
- estimated_intensity
- district centroid
- district area

C. Демография:
- population_total
- population_density

D. Застройка:
- building_count
- building_density
- built_up_area
- residential_ratio
- critical_facilities_count

E. Условия территории:
- soil_type
- vs30_proxy
- elevation_mean
- slope_mean
- site_risk_score

F. Производные:
- vulnerability_score
- exposure_score
- interaction features:
  - magnitude × population_density
  - magnitude × building_density
  - intensity × vulnerability_score
  - intensity × critical_facilities_count

Если прямых данных по age of buildings нет,
реализуй proxy-подход и выдели это отдельно в коде:
например:
- high-density old urban core proxy
- residential density proxy
- central district vulnerability proxy

========================
МОДЕЛИ
========================

Сделай отдельные модели для 3 target-переменных.

1. fatalities
   - либо 2-stage:
     a) classification: any fatalities or not
     b) regression: number of fatalities
   - либо честно объясни, если делаешь только regression

2. economic_loss
   - regression

3. buildings_damaged
   - regression

Минимум реализовать:
- baseline model
- stronger tree-based model

Например:
- RandomForest
- XGBoost / LightGBM, если доступно

Обязательно:
- train/test split
- cross-validation
- random_state
- защита от leakage
- отдельные метрики на train и test

Метрики:
- classification: Precision, Recall, F1, ROC-AUC
- regression: MAE, RMSE, R²

Если uncertainty не реализована полноценно,
сделай хотя бы простую approximation:
- ensemble-based spread
или
- quantile estimation
Но если не получится — честно отметь.

========================
ВЫВОД РЕЗУЛЬТАТА
========================

Система должна по входному событию землетрясения возвращать прогноз по районам.

Формат результата:
JSON с полями:
- district_id
- district_name
- est_fatalities
- est_economic_loss
- est_buildings_damaged
- confidence_score
- recommended_resources
- explanation
- timestamp

recommended_resources должен содержать хотя бы:
- rescue_teams
- medical_kits
- temporary_shelters

explanation должен коротко объяснять, почему район оценен как более или менее рискованный.

========================
API
========================

Сделай FastAPI backend.

Нужны endpoints:
1. POST /predict
   - принимает earthquake event
   - возвращает прогноз по всем районам выбранного города

2. GET /health
   - проверка состояния сервиса

3. POST /retrain
   - запускает переобучение моделей

4. GET /metrics
   - возвращает последние метрики моделей

========================
КАЧЕСТВО КОДА
========================

Код должен быть:
- структурным
- рабочим
- понятным
- с комментариями
- с обработкой ошибок
- с логированием
- без псевдокода
- без пропусков типа “TODO: implement later”, кроме явно опциональных модулей

Сделай:
- requirements.txt
- README.md
- пример .env
- пример запуска
- пример запроса к API
- пример ответа API

========================
ТЕСТЫ
========================

Добавь тесты:
- загрузка данных
- spatial join
- feature engineering
- обучение модели
- инференс
- API response format

========================
ЧТО НЕЛЬЗЯ ДЕЛАТЬ
========================

Нельзя:
- писать только теорию
- писать только архитектуру без кода
- делать фальшивую реализацию
- заявлять, что модуль работает, если он не реализован
- использовать заглушки вместо основного pipeline без пометки
- скрывать ограничения данных

Если какой-то компонент реализуется упрощенно, прямо напиши это в комментарии и README.

========================
ФИНАЛЬНЫЙ РЕЗУЛЬТАТ
========================

В ответе сразу выдай:

1. полную структуру проекта;
2. полный код всех основных файлов;
3. SQL-схему БД;
4. README;
5. пример запуска;
6. пример JSON-ответа;
7. список ограничений;
8. что реализовано полностью, а что в MVP-версии.

Пиши код последовательно, файл за файлом.
Не останавливайся на уровне плана.
Сразу делай реализацию. Важно: не ограничивайся описанием. Сразу пиши код проекта полностью, начиная со структуры директорий и файлов.
Если из-за объема не помещается в один ответ, продолжай с места остановки и не сокращай реализацию. Перед каждым файлом коротко пиши его путь.
После каждого файла пиши, зачем он нужен.
Не пропускай ключевые файлы.
Если какой-то источник данных недоступен напрямую, реализуй адаптер с честной пометкой fallback/proxy.Ты не только  аналитик и не консультант. Ты именно разработчик, который должен выдать рабочий код проекта.
"""