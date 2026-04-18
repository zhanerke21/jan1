"""
Тесты для системы прогнозирования землетрясений.
"""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.geo import haversine, estimate_mmi
from etl.transform import transform_event_district, compute_vulnerability_score
from ml.preprocessing import add_synthetic_targets


class TestGeo(unittest.TestCase):
    """Тесты гео-функций."""

    def test_haversine_same_point(self):
        """Одинаковые точки = 0 км."""
        dist = haversine(43.25, 76.92, 43.25, 76.92)
        self.assertAlmostEqual(dist, 0, places=2)

    def test_haversine_almaty_chengdu(self):
        """Алматы-Чэнду ~2900 км."""
        dist = haversine(43.25, 76.92, 30.57, 104.07)
        self.assertTrue(2500 < dist < 3500)

    def test_mmi_zero_mag(self):
        """Нулевая магнитуда = 0 MMI."""
        mmi = estimate_mmi(0, 10, 1.0)
        self.assertEqual(mmi, 0.0)

    def test_mmi_strong_earthquake(self):
        """Сильное землетрясение даёт высокую MMI."""
        mmi = estimate_mmi(7.0, 10, 1.2)
        self.assertGreater(mmi, 2)


class TestTransform(unittest.TestCase):
    """Тесты трансформации данных."""

    def test_vulnerability_score(self):
        """Score уязвимости в диапазоне 0-1."""
        score = compute_vulnerability_score("soft_clay", 500, 8000)
        self.assertTrue(0 <= score <= 1)

    def test_transform_outside_radius(self):
        """Район вне радиуса влияния = None."""
        eq = {"event_id": "test", "latitude": 43.25, "longitude": 76.92,
              "magnitude": 5.0, "depth_km": 15}
        district = {"district_id": 1, "city_id": 1, "centroid_lat": 50.0,
                    "centroid_lon": 80.0, "population_total": 300000,
                    "population_density": 6000, "building_count": 15000,
                    "building_density": 300, "soil_type": "alluvial",
                    "vs30_proxy": 350, "site_risk_score": 0.5,
                    "critical_facilities_count": 10}

        result = transform_event_district(eq, district)
        self.assertIsNone(result)

    def test_transform_inside_radius(self):
        """Район внутри радиуса = признаки."""
        eq = {"event_id": "test", "latitude": 43.25, "longitude": 76.92,
              "magnitude": 5.0, "depth_km": 15}
        district = {"district_id": 1, "city_id": 1, "centroid_lat": 43.23,
                    "centroid_lon": 76.91, "population_total": 300000,
                    "population_density": 6000, "building_count": 15000,
                    "building_density": 300, "soil_type": "alluvial",
                    "vs30_proxy": 350, "site_risk_score": 0.5,
                    "critical_facilities_count": 10}

        result = transform_event_district(eq, district)
        self.assertIsNotNone(result)
        self.assertIn("estimated_intensity", result)
        self.assertIn("vulnerability_score", result)


class TestPreprocessing(unittest.TestCase):
    """Тесты предобработки."""

    def test_synthetic_targets(self):
        """Синтетические target-переменные добавлены."""
        features = [{
            "event_id": "test",
            "district_id": 1,
            "magnitude": 6.0,
            "estimated_intensity": 5.0,
            "population_total": 300000,
            "building_count": 15000,
            "distance_to_epicenter_km": 10,
            "vulnerability_score": 0.5,
        }]
        result = add_synthetic_targets(features)
        self.assertIn("target_fatalities", result[0])
        self.assertIn("target_economic_loss", result[0])
        self.assertIn("target_buildings_damaged", result[0])


class TestAPI(unittest.TestCase):
    """Тесты API."""

    def test_health_endpoint(self):
        """Health endpoint работает."""
        from fastapi.testclient import TestClient
        from api.app import app
        client = TestClient(app)
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("status", data)


if __name__ == "__main__":
    unittest.main()
