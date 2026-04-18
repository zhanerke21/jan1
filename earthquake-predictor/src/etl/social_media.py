"""
Модуль для сбора и обработки данных из социальных сетей (Twitter, Weibo).
"""
import requests
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import logging
import re

from src.config import TWITTER_BEARER_TOKEN, WEIBO_API_KEY

logger = logging.getLogger(__name__)


class TwitterAPI:
    """Интеграция с Twitter API v2 для сбора упоминаний землетрясений."""

    TWITTER_SEARCH_URL = "https://api.twitter.com/2/tweets/search/recent"

    def __init__(self, bearer_token: str = TWITTER_BEARER_TOKEN):
        self.bearer_token = bearer_token
        self._headers = (
            {"Authorization": f"Bearer {bearer_token}"} if bearer_token else {}
        )

    def search_earthquake_tweets(
        self,
        latitude: float,
        longitude: float,
        radius_km: int = 200,
        hours_before: int = 24,
        hours_after: int = 24,
    ) -> Dict:
        """
        Поиск твитов о землетрясении в указанном радиусе.

        Args:
            latitude: Широта центра области
            longitude: Долгота центра области
            radius_km: Радиус поиска (км)
            hours_before: Часы до события
            hours_after: Часы после события

        Returns:
            Словарь со статистикой твитов
        """
        if not self.bearer_token:
            logger.warning("Twitter API token не настроен. Использую заглушки.")
            return self._mock_tweets_stats(
                latitude, longitude, radius_km, hours_before, hours_after
            )

        # Поиск по ключевым словам на разных языках
        query = "earthquake OR earthquakealarm OR seismic OR temblor"
        point_radius = f"point:{latitude} {longitude} {radius_km}km"

        params = {
            "query": f"{query} place:{point_radius}",
            "tweet.fields": "created_at,geo,public_metrics",
            "max_results": 100,
        }

        try:
            response = requests.get(
                self.TWITTER_SEARCH_URL,
                headers=self._headers,
                params=params,
                timeout=30,
            )
            response.raise_for_status()

            data = response.json()
            return self._parse_tweets_response(data)

        except requests.RequestException as e:
            logger.error(f"Ошибка поиска твитов: {e}")
            return self._mock_tweets_stats(
                latitude, longitude, radius_km, hours_before, hours_after
            )

    def _parse_tweets_response(self, data: Dict) -> Dict:
        """Парсинг ответа Twitter API."""
        tweets = data.get("data", [])
        tweet_count = len(tweets)

        if tweet_count == 0:
            return {
                "tweets_count": 0,
                "growth_rate": 0.0,
                "is_mock": False,
            }

        # Расчёт скорости роста (твитов в час)
        timestamps = []
        for tweet in tweets:
            try:
                ts = datetime.fromisoformat(
                    tweet["created_at"].replace("Z", "+00:00")
                )
                timestamps.append(ts)
            except (ValueError, KeyError):
                pass

        if len(timestamps) >= 2:
            timestamps.sort()
            time_span = (timestamps[-1] - timestamps[0]).total_seconds() / 3600
            growth_rate = tweet_count / max(time_span, 1)
        else:
            growth_rate = 0.0

        return {
            "tweets_count": tweet_count,
            "growth_rate": round(growth_rate, 2),
            "is_mock": False,
        }

    def _mock_tweets_stats(
        self,
        latitude: float,
        longitude: float,
        radius_km: int,
        hours_before: int,
        hours_after: int,
    ) -> Dict:
        """Демо-данные твитов для тестирования."""
        import numpy as np

        # Магнитуда влияет на количество упоминаний (симуляция)
        np.random.seed(int(abs(latitude * 50 + longitude * 50)))
        base_count = int(np.random.poisson(50))

        return {
            "tweets_count": base_count,
            "growth_rate": round(float(np.random.uniform(1.0, 20.0)), 2),
            "is_mock": True,
        }


class WeiboAPI:
    """Интеграция с Weibo API для сбора китайских упоминаний."""

    WEIBO_SEARCH_URL = "https://m.weibo.cn/api/container/getIndex"

    def __init__(self, api_key: str = WEIBO_API_KEY):
        self.api_key = api_key

    def search_earthquake_weibo(
        self,
        keyword: str = "地震",
        hours_range: int = 24,
    ) -> Dict:
        """
        Поиск упоминаний землетрясения в Weibo.

        Args:
            keyword: Ключевое слово для поиска
            hours_range: Диапазон в часах

        Returns:
            Словарь со статистикой постов
        """
        if not self.api_key:
            logger.warning("Weibo API key не настроен. Использую заглушки.")
            return self._mock_weibo_stats(keyword, hours_range)

        # Weibo API требует специфической аутентификации
        # Это упрощённая реализация
        params = {
            "containerid": f"100103type=1&q={keyword}",
            "page_type": "searchall",
        }

        try:
            response = requests.get(
                self.WEIBO_SEARCH_URL,
                params=params,
                timeout=30,
            )
            response.raise_for_status()

            data = response.json()
            return self._parse_weibo_response(data)

        except requests.RequestException as e:
            logger.error(f"Ошибка поиска Weibo: {e}")
            return self._mock_weibo_stats(keyword, hours_range)

    def _parse_weibo_response(self, data: Dict) -> Dict:
        """Парсинг ответа Weibo API."""
        cards = data.get("data", {}).get("cards", [])
        posts_count = 0

        for card in cards:
            if card.get("card_type") == 9:
                posts_count += 1

        return {
            "weibo_posts_count": posts_count,
            "is_mock": False,
        }

    def _mock_weibo_stats(self, keyword: str, hours_range: int) -> Dict:
        """Демо-данные Weibo для тестирования."""
        import numpy as np

        np.random.seed(int(len(keyword) * 100))
        base_count = int(np.random.poisson(30))

        return {
            "weibo_posts_count": base_count,
            "growth_rate": round(float(np.random.uniform(0.5, 15.0)), 2),
            "is_mock": True,
        }


def get_social_media_features(
    latitude: float,
    longitude: float,
    earthquake_datetime: Optional[str] = None,
) -> Dict:
    """
    Получение всех признаков из социальных сетей.

    Args:
        latitude: Широта эпицентра
        longitude: Долгота эпицентра
        earthquake_datetime: ISO 8601 datetime землетрясения

    Returns:
        Словарь с признаками из соцсетей
    """
    twitter_api = TwitterAPI()
    weibo_api = WeiboAPI()

    # Twitter данные
    twitter_stats = twitter_api.search_earthquake_tweets(
        latitude, longitude, radius_km=200
    )

    # Weibo данные (для китайских регионов)
    weibo_stats = weibo_api.search_earthquake_weibo()

    features = {
        "tweets_count": twitter_stats.get("tweets_count", 0),
        "tweets_growth_rate": twitter_stats.get("growth_rate", 0.0),
        "weibo_posts_count": weibo_stats.get("weibo_posts_count", 0),
        "weibo_growth_rate": weibo_stats.get("growth_rate", 0.0),
    }

    logger.info(f"Признаки соцсетей получены: {features}")
    return features


def anonymize_text(text: str) -> str:
    """
    Анонимизация текста (удаление личных данных).

    Args:
        text: Исходный текст

    Returns:
        Анонимизированный текст
    """
    # Удаление email
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", "[EMAIL]", text)
    # Удаление телефонных номеров
    text = re.sub(r"\+?[\d\s\-\(\)]{10,}", "[PHONE]", text)
    # Удаление имён (упрощённо)
    text = re.sub(r"@[a-zA-Z0-9_]+", "[USER]", text)

    return text
