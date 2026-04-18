"""
Модуль для расчёта рекомендованных ресурсов спасателей.
Эвристический расчёт на основе ожидаемых пострадавших.
"""
from typing import Dict
import logging

logger = logging.getLogger(__name__)


def calculate_resources(
    est_fatalities: float,
    est_econ_loss: float,
    est_buildings_damaged: float,
    population: int = 0,
) -> Dict[str, int]:
    """
    Расчёт рекомендованных ресурсов для района.

    Эвристики:
    - На каждые 10 ожидаемых пострадавших (жертвы + раненые) – 1 спасательная команда
    - На 100 человек受影响 – 50 мед. комплектов
    - На 100 разрушенных зданий – 20 палаток

    Args:
        est_fatalities: Ожидаемое число погибших
        est_econ_loss: Ожидаемый экономический ущерб (USD)
        est_buildings_damaged: Ожидаемое число разрушенных зданий
        population: Население района

    Returns:
        Словарь с рекомендуемыми ресурсами
    """
    # Оценка общего числа пострадавших (жертвы + раненые ~ 3x от жертв)
    est_affected = max(est_fatalities * 4, 1)  # минимум 1

    # Спасательные команды: 1 на каждые 10 пострадавших
    rescue_teams = max(1, int(est_affected / 10))

    # Медицинские комплекты: 50 на 100 человек受影响
    med_kits = max(10, int(est_affected * 0.5))

    # Палатки: 20 на 100 разрушенных зданий
    tents = max(0, int(est_buildings_damaged / 5))

    # Дополнительная корректировка по ущербу
    if est_econ_loss > 1_000_000:
        rescue_teams = int(rescue_teams * 1.5)
        med_kits = int(med_kits * 1.5)
        tents = int(tents * 1.5)

    resources = {
        "rescue_teams": rescue_teams,
        "med_kits": med_kits,
        "tents": tents,
    }

    logger.info(f"Ресурсы рассчитаны: {resources}")
    return resources


def calculate_resources_batch(
    predictions: list,
) -> list:
    """
    Расчёт ресурсов для нескольких районов.

    Args:
        predictions: Список словарей с прогнозами

    Returns:
        Список прогнозов с добавленными ресурсами
    """
    for pred in predictions:
        pred["recommended_resources"] = calculate_resources(
            est_fatalities=pred.get("est_fatalities_mean", 0),
            est_econ_loss=pred.get("est_econ_loss_mean", 0),
            est_buildings_damaged=pred.get("est_buildings_damaged_mean", 0),
            population=pred.get("population", 0),
        )
    return predictions
