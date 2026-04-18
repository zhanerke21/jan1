"""
EM-DAT loader (MVP: proxy подход, так как API требует регистрации).
Реальный источник: https://public.emdat.be/
Для MVP используем fallback данные.
"""
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class EMDATLoader:
    """Загрузка данных из EM-DAT (MVP: fallback данные)."""

    def fetch_earthquake_impacts(self, country: str = "", years: int = 30) -> List[Dict]:
        """
        Загрузка impact данных из EM-DAT.
        MVP: используем proxy данные, так как API требует регистрации.
        """
        logger.warning("EM-DAT: MVP режим, proxy данные")
        return self._proxy_impacts(country)

    def _proxy_impacts(self, country: str) -> List[Dict]:
        """Proxy impact данные на основе известных исторических событий."""
        return [
            {"event_id": f"emdat_1989_loma_prieta", "source": "emdat_proxy",
             "total_deaths": 63, "economic_loss_usd": 6e9, "magnitude": 6.9,
             "latitude": 37.04, "longitude": -121.88},
            {"event_id": f"emdat_2008_sichuan", "source": "emdat_proxy",
             "total_deaths": 69000, "economic_loss_usd": 150e9, "magnitude": 7.9,
             "latitude": 31.0, "longitude": 103.4},
            {"event_id": f"emdat_2011_tohoku", "source": "emdat_proxy",
             "total_deaths": 18500, "economic_loss_usd": 360e9, "magnitude": 9.1,
             "latitude": 38.32, "longitude": 142.37},
        ]
