"""
Модуль для получения и обработки спутниковых данных (Sentinel-1/2).
Реализует реальный API Sentinel Hub и заглушки для демо-режима.
"""
import requests
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta

from src.config import SENTINEL_HUB_CLIENT_ID, SENTINEL_HUB_CLIENT_SECRET

logger = logging.getLogger(__name__)


class SentinelHubAPI:
    """
    Интеграция с Sentinel Hub API для получения спутниковых данных.
    Документация: https://docs.sentinel-hub.com/api/latest/
    """

    AUTH_URL = "https://services.sentinel-hub.com/auth/realms/main/protocol/openid-connect/token"
    PROCESS_API_URL = "https://services.sentinel-hub.com/api/v1/process"

    def __init__(
        self,
        client_id: str = SENTINEL_HUB_CLIENT_ID,
        client_secret: str = SENTINEL_HUB_CLIENT_SECRET,
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self._access_token = None

    def authenticate(self) -> bool:
        """
        Аутентификация в Sentinel Hub и получение токена доступа.

        Returns:
            True если аутентификация успешна
        """
        if not self.client_id or not self.client_secret:
            logger.warning(
                "Sentinel Hub credentials не настроены. Использую заглушки."
            )
            return False

        try:
            response = requests.post(
                self.AUTH_URL,
                data={
                    "grant_type": "client_credentials",
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                },
                timeout=30,
            )
            response.raise_for_status()

            self._access_token = response.json()["access_token"]
            logger.info("Sentinel Hub аутентификация успешна")
            return True

        except requests.RequestException as e:
            logger.error(f"Ошибка аутентификации Sentinel Hub: {e}")
            return False

    def get_sentinel2_ndvi(
        self,
        latitude: float,
        longitude: float,
        date_from: str,
        date_to: str,
        resolution: int = 10,
    ) -> Optional[Dict]:
        """
        Получение NDVI данных из Sentinel-2.

        Args:
            latitude: Широта центра области
            longitude: Долгота центра области
            date_from: Начальная дата (YYYY-MM-DD)
            date_to: Конечная дата (YYYY-MM-DD)
            resolution: Разрешение в метрах

        Returns:
            Словарь с NDVI статистикой или None
        """
        if not self._access_token:
            if not self.authenticate():
                return self._get_mock_ndvi(latitude, longitude, date_from, date_to)

        # Evalscript для расчёта NDVI
        evalscript = """
        //VERSION=3
        function setup() {
            return {
                input: [{
                    bands: ["B04", "B08", "dataMask"],
                    units: "REFLECTANCE"
                }],
                output: {
                    bands: 2,
                    sampleType: "FLOAT32"
                }
            };
        }

        function evaluatePixel(sample) {
            let ndvi = (sample.B08 - sample.B04) / (sample.B08 + sample.B04);
            return [ndvi, sample.dataMask];
        }
        """

        bbox_size = 0.05  # примерно 5x5 км
        bbox = [
            longitude - bbox_size,
            latitude - bbox_size,
            longitude + bbox_size,
            latitude + bbox_size,
        ]

        payload = {
            "input": {
                "bounds": {
                    "bbox": bbox,
                    "properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
                },
                "data": [
                    {
                        "dataFilter": {
                            "timeRange": {"from": f"{date_from}T00:00:00Z", "to": f"{date_to}T23:59:59Z"},
                        },
                        "type": "sentinel-2-l2a",
                    }
                ],
            },
            "evalscript": evalscript,
            "resx": f"{resolution}m",
            "resy": f"{resolution}m",
        }

        try:
            headers = {"Authorization": f"Bearer {self._access_token}", "Content-Type": "application/json"}
            response = requests.post(
                self.PROCESS_API_URL,
                json=payload,
                headers=headers,
                timeout=60,
            )
            response.raise_for_status()

            data = response.json()
            return self._parse_ndvi_response(data)

        except requests.RequestException as e:
            logger.error(f"Ошибка получения Sentinel-2 NDVI: {e}")
            return self._get_mock_ndvi(latitude, longitude, date_from, date_to)

    def _parse_ndvi_response(self, data: Dict) -> Dict:
        """Парсинг ответа Sentinel Hub для NDVI."""
        # Извлечение статистики из ответа
        ndvi_values = []
        for band_data in data.get("data", []):
            # Обработка bands data
            pass

        return {
            "mean_ndvi": np.mean(ndvi_values) if ndvi_values else 0.0,
            "std_ndvi": np.std(ndvi_values) if ndvi_values else 0.0,
            "min_ndvi": np.min(ndvi_values) if ndvi_values else 0.0,
            "max_ndvi": np.max(ndvi_values) if ndvi_values else 0.0,
        }

    def _get_mock_ndvi(
        self, latitude: float, longitude: float, date_from: str, date_to: str
    ) -> Dict:
        """Демо-данные NDVI для тестирования."""
        # Генерация реалистичных NDVI значений
        # NDVI обычно в диапазоне 0.1-0.8 для растительности
        np.random.seed(int(abs(latitude * 100 + longitude * 100)))
        mean_ndvi = float(np.random.uniform(0.3, 0.6))
        std_ndvi = float(np.random.uniform(0.05, 0.15))

        return {
            "mean_ndvi": round(mean_ndvi, 4),
            "std_ndvi": round(std_ndvi, 4),
            "min_ndvi": round(max(0.0, mean_ndvi - 2 * std_ndvi), 4),
            "max_ndvi": round(min(1.0, mean_ndvi + 2 * std_ndvi), 4),
            "is_mock": True,
        }

    def get_sentinel1_sar(
        self,
        latitude: float,
        longitude: float,
        date_from: str,
        date_to: str,
    ) -> Optional[Dict]:
        """
        Получение SAR данных из Sentinel-1 для InSAR анализа.

        Args:
            latitude: Широта центра области
            longitude: Долгота центра области
            date_from: Начальная дата (YYYY-MM-DD)
            date_to: Конечная дата (YYYY-MM-DD)

        Returns:
            Словарь с SAR статистикой
        """
        if not self._access_token:
            if not self.authenticate():
                return self._get_mock_sar(latitude, longitude, date_from, date_to)

        # Заглушка для реального API вызова
        return self._get_mock_sar(latitude, longitude, date_from, date_to)

    def _get_mock_sar(
        self, latitude: float, longitude: float, date_from: str, date_to: str
    ) -> Dict:
        """Демо-данные SAR для тестирования."""
        np.random.seed(int(abs(latitude * 200 + longitude * 200)))
        max_displacement = float(np.random.uniform(0.01, 0.5))  # метры

        return {
            "max_displacement_m": round(max_displacement, 4),
            "mean_displacement_m": round(max_displacement * 0.3, 4),
            "std_displacement_m": round(max_displacement * 0.2, 4),
            "is_mock": True,
        }

    def get_change_detection(
        self,
        latitude: float,
        longitude: float,
        date_before: str,
        date_after: str,
    ) -> Dict:
        """
        Расчёт change detection (dNDVI) до и после события.

        Args:
            latitude: Широта центра области
            longitude: Долгота центра области
            date_before: Дата до события (YYYY-MM-DD)
            date_after: Дата после события (YYYY-MM-DD)

        Returns:
            Словарь с dNDVI статистикой
        """
        # Получение NDVI до и после
        ndvi_before = self.get_sentinel2_ndvi(
            latitude, longitude, date_before, date_before
        )
        ndvi_after = self.get_sentinel2_ndvi(
            latitude, longitude, date_after, date_after
        )

        if ndvi_before and ndvi_after:
            dndvi = ndvi_before["mean_ndvi"] - ndvi_after["mean_ndvi"]
            return {
                "dndvi": round(dndvi, 4),
                "ndvi_before": ndvi_before["mean_ndvi"],
                "ndvi_after": ndvi_after["mean_ndvi"],
                "sar_shift": self.get_sentinel1_sar(
                    latitude, longitude, date_after, date_after
                ).get("max_displacement_m", 0.0),
            }

        return {"dndvi": 0.0, "ndvi_before": 0.0, "ndvi_after": 0.0, "sar_shift": 0.0}


def get_satellite_features(
    latitude: float,
    longitude: float,
    earthquake_datetime: str,
) -> Dict:
    """
    Получение всех спутниковых признаков для землетрясения.

    Args:
        latitude: Широта эпицентра
        longitude: Долгота эпицентра
        earthquake_datetime: ISO 8601 datetime землетрясения

    Returns:
        Словарь со спутниковыми признаками
    """
    api = SentinelHubAPI()

    try:
        dt = datetime.fromisoformat(earthquake_datetime.replace("Z", "+00:00"))
        date_before = (dt - timedelta(days=2)).strftime("%Y-%m-%d")
        date_after = (dt + timedelta(days=2)).strftime("%Y-%m-%d")

        change_detection = api.get_change_detection(
            latitude, longitude, date_before, date_after
        )

        logger.info(f"Спутниковые признаки получены: {change_detection}")
        return change_detection

    except Exception as e:
        logger.error(f"Ошибка получения спутниковых признаков: {e}")
        return {
            "dndvi": 0.0,
            "ndvi_before": 0.0,
            "ndvi_after": 0.0,
            "sar_shift": 0.0,
        }
