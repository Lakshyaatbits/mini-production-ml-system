"""API contract tests (skipped automatically if fastapi/httpx are not installed)."""
import importlib.util
import os
import unittest

HAVE = all(importlib.util.find_spec(m) for m in ("fastapi", "httpx", "pydantic"))
GOOD = {"transaction_id": "T1", "time_seconds": 150000.0, "amount": 42.5, "v14": -3.0}


@unittest.skipUnless(HAVE, "fastapi/httpx/pydantic not installed")
class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from src.serving import app as app_module
        cls.client = TestClient(app_module.app)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertIn(r.json()["status"], ("ok", "degraded"))

    def test_predict_ok(self):
        r = self.client.post("/predict", json=GOOD)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn(r.json()["decision"], ("review", "approve"))

    def test_malformed_payloads_return_422(self):
        for bad in ({"transaction_id": "x"}, dict(GOOD, amount=-1), dict(GOOD, amount="abc"), dict(GOOD, surprise=1)):
            self.assertEqual(self.client.post("/predict", json=bad).status_code, 422, bad)
        self.assertEqual(self.client.post("/predict", content=b"{not json", headers={"content-type": "application/json"}).status_code, 422)

    def test_batch_endpoint(self):
        r = self.client.post("/predict_batch", json={"transactions": [GOOD, dict(GOOD, transaction_id="T2")]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["count"], 2)
