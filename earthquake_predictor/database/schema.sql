-- SQL схема базы данных для системы прогнозирования землетрясений
-- SQLite / PostgreSQL совместимая

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- Города
CREATE TABLE IF NOT EXISTS cities (
    city_id INTEGER PRIMARY KEY,
    city_name TEXT NOT NULL UNIQUE,
    country TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    population INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Районы
CREATE TABLE IF NOT EXISTS districts (
    district_id INTEGER PRIMARY KEY,
    city_id INTEGER NOT NULL REFERENCES cities(city_id),
    district_name TEXT NOT NULL,
    area_km2 REAL,
    centroid_lat REAL NOT NULL,
    centroid_lon REAL NOT NULL,
    geometry TEXT,  -- GeoJSON polygon
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(city_id, district_name)
);

-- Землетрясения
CREATE TABLE IF NOT EXISTS earthquakes (
    event_id TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT 'usgs',
    time_utc TIMESTAMP NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    depth_km REAL,
    magnitude REAL NOT NULL,
    place TEXT,
    status TEXT DEFAULT 'reviewed',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Воздействия землетрясений (из NOAA/EM-DAT)
CREATE TABLE IF NOT EXISTS earthquake_impacts (
    impact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL REFERENCES earthquakes(event_id),
    source TEXT NOT NULL,
    total_deaths INTEGER DEFAULT 0,
    total_injured INTEGER DEFAULT 0,
    houses_damaged INTEGER DEFAULT 0,
    houses_destroyed INTEGER DEFAULT 0,
    economic_loss_usd REAL DEFAULT 0,
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Население районов
CREATE TABLE IF NOT EXISTS district_population (
    district_id INTEGER NOT NULL REFERENCES districts(district_id),
    year INTEGER NOT NULL DEFAULT 2024,
    population_total INTEGER NOT NULL,
    population_density REAL,
    PRIMARY KEY (district_id, year)
);

-- Здания районов
CREATE TABLE IF NOT EXISTS district_buildings (
    district_id INTEGER PRIMARY KEY REFERENCES districts(district_id),
    year INTEGER NOT NULL DEFAULT 2024,
    building_count INTEGER NOT NULL,
    building_density REAL,
    built_up_area REAL,
    residential_ratio REAL DEFAULT 0.7,
    critical_facilities_count INTEGER DEFAULT 0,
    avg_building_age_year REAL DEFAULT 30,
    old_building_ratio REAL DEFAULT 0.25
);

-- Условия территории районов
CREATE TABLE IF NOT EXISTS district_site_conditions (
    district_id INTEGER PRIMARY KEY REFERENCES districts(district_id),
    soil_type TEXT,
    vs30_proxy REAL,
    elevation_mean REAL,
    slope_mean REAL,
    site_risk_score REAL,
    road_density REAL DEFAULT 3.0,
    hospital_count INTEGER DEFAULT 3,
    critical_infrastructure_density REAL DEFAULT 0.3,
    emergency_access_score REAL DEFAULT 0.6
);

-- Признаки событие+район (основная таблица для ML)
CREATE TABLE IF NOT EXISTS event_district_features (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL REFERENCES earthquakes(event_id),
    district_id INTEGER NOT NULL REFERENCES districts(district_id),
    distance_to_epicenter_km REAL,
    estimated_intensity REAL,
    population_total INTEGER,
    population_density REAL,
    building_count INTEGER,
    building_density REAL,
    built_up_area REAL,
    critical_facilities_count INTEGER,
    soil_type TEXT,
    vs30_proxy REAL,
    slope_mean REAL,
    site_risk_score REAL,
    vulnerability_score REAL,
    magnitude REAL,
    depth_km REAL,
    -- Interaction features
    mag_x_pop_density REAL,
    mag_x_bld_density REAL,
    intensity_x_vulnerability REAL,
    intensity_x_critical REAL,
    -- Targets
    target_fatalities REAL DEFAULT 0,
    target_economic_loss REAL DEFAULT 0,
    target_buildings_damaged REAL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(event_id, district_id)
);

-- Метрики моделей
CREATE TABLE IF NOT EXISTS model_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    metric_type TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    metric_value REAL NOT NULL,
    train_or_test TEXT NOT NULL DEFAULT 'test',
    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Индексы для производительности
CREATE INDEX IF NOT EXISTS idx_earthquakes_mag ON earthquakes(magnitude);
CREATE INDEX IF NOT EXISTS idx_earthquakes_time ON earthquakes(time_utc);
CREATE INDEX IF NOT EXISTS idx_edf_event ON event_district_features(event_id);
CREATE INDEX IF NOT EXISTS idx_edf_district ON event_district_features(district_id);
CREATE INDEX IF NOT EXISTS idx_edf_intensity ON event_district_features(estimated_intensity);
