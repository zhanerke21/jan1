"""
Target allocation module: распределяет event-level targets по районам.

Этот модуль формализует процесс распределения последствий землетрясения
(event-level fatalities, economic_loss, buildings) между районами города.

Allocation weights — пять компонентов:
1. exposure_weight: население × расстояние (кто ближе и больше — тот больше пострадает)
2. vulnerability_weight: уязвимость района (грунт, плотность застройки, плотность населения)
3. infrastructure_weight: критическая инфраструктура (больницы, школы, пожарные)
4. building_age_weight: доля старых зданий (более хрупкие)
5. intensity_weight: расчётная интенсивность сотрясения (MMI) для данного района

Итоговый вес = exposure^α × vulnerability^β × infrastructure^γ × building_age^δ × intensity^ε
где α,β,γ,δ,ε — гиперпараметры (по умолчанию = 1.0).

Режимы работы:
- strict_real_targets_only: использует только district-level records с target_type='allocated'
- mixed_real_and_allocated: использует все records
- full_proxy_mode: если нет реальных данных — генерирует синтетические
"""
import numpy as np
import csv
import logging
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from utils.config import BASE_DIR

logger = logging.getLogger(__name__)

# Гиперпараметры весов allocation
ALLOCATION_WEIGHTS = {
    "exposure": 1.0,
    "vulnerability": 1.0,
    "infrastructure": 0.5,
    "building_age": 0.5,
    "intensity": 1.5,
}


def compute_allocation_weights(
    districts: List[Dict],
    event_lat: float,
    event_lon: float,
    event_magnitude: float,
) -> Tuple[List[float], List[Dict]]:
    """
    Вычисляет 5-компонентные веса распределения event-level targets.

    Returns:
        (weights, district_info) — нормализованные веса и промежуточные значения
    """
    from etl.transform import haversine, estimate_intensity

    raw_scores = []
    district_info = []

    for d in districts:
        dist = haversine(event_lat, event_lon, d['centroid_lat'], d['centroid_lon'])
        pop = d.get('population_total', 0) or 0
        vuln = d.get('vulnerability_score', 0.5)
        bld = d.get('building_count', 0) or 0
        old_ratio = d.get('old_building_ratio', 0.25)
        infra_density = d.get('critical_infrastructure_density', 0.3)
        soil = d.get('soil_type', 'alluvial')

        # 1. Exposure: population × distance decay
        dist_decay = np.exp(-dist / 50.0)
        exposure = pop * dist_decay

        # 2. Vulnerability
        vulnerability = vuln

        # 3. Infrastructure
        infrastructure = infra_density

        # 4. Building age
        building_age = old_ratio

        # 5. Intensity (MMI)
        intensity = estimate_intensity(event_magnitude, dist, soil)

        # Composite weight
        w = (
            (max(exposure, 1) ** ALLOCATION_WEIGHTS["exposure"])
            * (max(vulnerability, 0.01) ** ALLOCATION_WEIGHTS["vulnerability"])
            * (max(infrastructure, 0.01) ** ALLOCATION_WEIGHTS["infrastructure"])
            * (max(building_age, 0.01) ** ALLOCATION_WEIGHTS["building_age"])
            * (max(intensity, 0.01) ** ALLOCATION_WEIGHTS["intensity"])
        )

        raw_scores.append(max(0, w))
        district_info.append({
            'district_id': d['district_id'],
            'district_name': d.get('district_name', ''),
            'city_id': d.get('city_id', 0),
            'distance_km': round(dist, 2),
            'population': pop,
            'vulnerability': vuln,
            'exposure_score': round(exposure, 2),
            'infrastructure_score': round(infrastructure, 4),
            'building_age_score': round(building_age, 4),
            'intensity': round(intensity, 3),
            'raw_weight': round(w, 4),
        })

    total = sum(raw_scores)
    if total > 0:
        weights = [s / total for s in raw_scores]
    else:
        n = len(raw_scores)
        weights = [1.0 / n] * n if n > 0 else []

    # Нормализуем raw scores для сохранения
    for info in district_info:
        info['allocation_weight'] = round(weights[district_info.index(info)], 6)

    return weights, district_info


def allocate_targets(
    event_total_fatalities: int,
    event_total_economic_loss: float,
    event_total_buildings: int,
    weights: List[float],
    district_info: List[Dict],
    event_id: str,
) -> List[Dict]:
    """
    Распределяет event-level targets по районам согласно weights.

    Returns:
        Список allocation records с промежуточными значениями.
    """
    results = []
    for w, info in zip(weights, district_info):
        results.append({
            'event_id': event_id,
            'district_id': info['district_id'],
            'district_name': info['district_name'],
            'city_id': info['city_id'],
            'raw_event_fatalities': event_total_fatalities,
            'raw_event_economic_loss': event_total_economic_loss,
            'raw_event_buildings': event_total_buildings,
            'allocation_weight': round(w, 6),
            'allocated_fatalities': round(event_total_fatalities * w, 2),
            'allocated_economic_loss': round(event_total_economic_loss * w, 2),
            'allocated_buildings_damaged': round(event_total_buildings * w, 2),
            'distance_km': info['distance_km'],
            'intensity': info['intensity'],
            'vulnerability': info['vulnerability'],
            'allocation_reason': (
                f"dist={info['distance_km']:.0f}km, MMI={info['intensity']:.1f}, "
                f"vuln={info['vulnerability']:.2f}, pop={info['population']:,}"
            ),
        })
    return results


def load_historical_district_targets(
    csv_path: Optional[str] = None,
    mode: str = "mixed_real_and_allocated",
) -> List[Dict]:
    """
    Загрузка historical district-level targets из CSV.

    Args:
        csv_path: путь к CSV (по умолчанию data/historical_earthquakes.csv)
        mode: 'strict_real_targets_only' | 'mixed_real_and_allocated' | 'full_proxy_mode'

    Returns:
        Список dicts с полями event_id, district_id, fatalities, economic_loss,
        buildings_damaged, target_type
    """
    if csv_path is None:
        csv_path = str(BASE_DIR / "data" / "historical_earthquakes.csv")

    records = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            target_type = row.get('target_type', 'allocated')

            # Фильтрация по режиму
            if mode == 'strict_real_targets_only':
                if target_type not in ('expert_est', 'regional'):
                    continue
            elif mode == 'full_proxy_mode':
                # В этом режиме используем всё как proxy
                pass

            records.append({
                'event_id': row['event_id'],
                'source': row['source'],
                'year': int(row['year']),
                'latitude': float(row['latitude']),
                'longitude': float(row['longitude']),
                'depth_km': float(row['depth_km']),
                'magnitude': float(row['magnitude']),
                'place': row['place'],
                'district_id': int(row['district_id']),
                'district_name': row['district_name'],
                'city_id': int(row['city_id']),
                'city_name': row['city_name'],
                'fatalities': int(row['fatalities']),
                'economic_loss_usd': float(row['economic_loss_usd']),
                'buildings_damaged': int(row['buildings_damaged']),
                'target_type': target_type,
                'notes': row.get('notes', ''),
            })

    logger.info(f"Загружено {len(records)} district-level historical записей (mode={mode})")
    return records


def generate_data_quality_report(records: List[Dict]) -> Dict:
    """
    Генерирует отчёт о качестве training данных.
    """
    total = len(records)
    if total == 0:
        return {"error": "No records"}

    n_fatalities_pos = sum(1 for r in records if r['fatalities'] > 0)
    n_loss_pos = sum(1 for r in records if r['economic_loss_usd'] > 0)
    n_bld_pos = sum(1 for r in records if r['buildings_damaged'] > 0)

    target_types = {}
    for r in records:
        tt = r['target_type']
        target_types[tt] = target_types.get(tt, 0) + 1

    cities = set(r['city_name'] for r in records)
    events = set(r['event_id'] for r in records)
    mags = [r['magnitude'] for r in records]

    return {
        "total_training_rows": total,
        "unique_events": len(events),
        "unique_cities": list(cities),
        "magnitude_range": [min(mags), max(mags)],
        "positive_fatalities": n_fatalities_pos,
        "positive_economic_loss": n_loss_pos,
        "positive_buildings_damaged": n_bld_pos,
        "positive_ratio_fatalities": round(n_fatalities_pos / total, 3),
        "positive_ratio_loss": round(n_loss_pos / total, 3),
        "positive_ratio_buildings": round(n_bld_pos / total, 3),
        "target_type_distribution": target_types,
        "real_or_expert_count": sum(v for k, v in target_types.items() if k in ('expert_est', 'regional')),
        "allocated_count": target_types.get('allocated', 0),
        "proxy_count": sum(v for k, v in target_types.items() if k in ('synthetic', 'zero_case')),
    }


def build_training_dataset(
    historical_records: List[Dict],
    districts_from_db: List[Dict],
) -> List[Dict]:
    """
    Формирует training dataset из historical district-level records.

    Для каждой записи формирует признаки из earthquake + district.
    """
    from etl.transform import transform_event_district

    district_map = {}
    for d in districts_from_db:
        district_map[d['district_id']] = d

    features_list = []
    for rec in historical_records:
        district = district_map.get(rec['district_id'])
        if not district:
            continue

        earthquake = {
            'event_id': rec['event_id'],
            'latitude': rec['latitude'],
            'longitude': rec['longitude'],
            'depth_km': rec['depth_km'],
            'magnitude': rec['magnitude'],
        }

        ft = transform_event_district(earthquake, district)
        if ft is None:
            continue

        ft['target_fatalities'] = float(rec['fatalities'])
        ft['target_economic_loss'] = float(rec['economic_loss_usd'])
        ft['target_buildings_damaged'] = float(rec['buildings_damaged'])
        ft['district_name'] = rec['district_name']
        ft['city_name'] = rec['city_name']
        ft['source'] = rec['source']
        ft['target_type'] = rec['target_type']
        ft['event_year'] = rec['year']

        features_list.append(ft)

    logger.info(f"Сформировано {len(features_list)} training примеров из historical data")
    return features_list
