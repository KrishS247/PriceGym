"""Integration tests for FastAPI + ONNX Runtime real-time pricing endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient

from price_gym.api.app import app, pricing_service


class _TinyDummyPolicy(nn.Module):
    """Lightweight deterministic fallback policy if policy.onnx is not yet exported."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(7, 1)
        with torch.no_grad():
            self.fc.weight.fill_(0.05)
            self.fc.bias.fill_(0.1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc(obs))


@pytest.fixture(scope="module", autouse=True)
def ensure_onnx_model(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Ensure a valid ONNX model is loaded into pricing_service for testing."""
    default_onnx = (
        Path(__file__).resolve().parents[1] / "artifacts" / "models" / "policy.onnx"
    )
    if default_onnx.exists():
        pricing_service.model_path = default_onnx
        pricing_service.load()
        return

    tmp_onnx = tmp_path_factory.mktemp("onnx_test") / "policy.onnx"
    dummy = _TinyDummyPolicy().eval()
    torch.onnx.export(
        dummy,
        (torch.zeros((1, 7), dtype=torch.float32),),
        str(tmp_onnx),
        input_names=["obs"],
        output_names=["action"],
        opset_version=17,
        dynamo=False,
    )
    pricing_service.model_path = tmp_onnx
    import os

    os.environ["PRICEGYM_ONNX_PATH"] = str(tmp_onnx)
    pricing_service.load()


def test_health_endpoint() -> None:
    """Verify GET /health returns status ok and model_loaded True."""
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True
        assert "policy.onnx" in data["model_path"]


def test_predict_price_valid_payload() -> None:
    """Verify POST /predict-price returns valid price within bounds and low latency."""
    payload = {
        "current_inventory": 320,
        "initial_inventory": 500,
        "current_day": 35,
        "episode_days": 90,
        "prev_price": 58.50,
        "comp_price": 61.00,
        "rolling_7d_demand": 5.8,
    }
    with TestClient(app) as client:
        resp = client.post("/predict-price", json=payload)
        assert resp.status_code == 200
        data = resp.json()

        assert 20.0 <= data["recommended_price"] <= 100.0
        assert data["expected_margin_per_unit"] == pytest.approx(
            data["recommended_price"] - 25.0, abs=1e-2
        )
        assert data["inference_latency_ms"] >= 0.0
        assert data["inference_latency_ms"] < 50.0


def test_predict_price_validation_error() -> None:
    """Verify POST /predict-price rejects negative inventory or invalid prices."""
    bad_payload = {
        "current_inventory": -10,
        "initial_inventory": 500,
        "current_day": 10,
        "episode_days": 90,
        "prev_price": 60.0,
        "comp_price": 60.0,
        "rolling_7d_demand": 5.0,
    }
    with TestClient(app) as client:
        resp = client.post("/predict-price", json=bad_payload)
        assert resp.status_code == 422

def test_lambda_handler_exported() -> None:
    """Verify Mangum AWS Lambda handler is wired to the FastAPI app."""
    from price_gym.api.app import handler

    assert handler is not None


def test_simulate_endpoint_deterministic() -> None:
    """Verify POST /simulate returns 90-day trajectories and deterministic KPIs."""
    payload = {
        "unit_cost": 25.0,
        "ref_price": 60.0,
        "min_price": 20.0,
        "max_price": 100.0,
        "initial_inventory": 500,
        "episode_days": 90,
        "base_demand": 6.5,
        "elasticity": 1.85,
        "seed": 42,
    }
    with TestClient(app) as client:
        r1 = client.post("/simulate", json=payload)
        r2 = client.post("/simulate", json=payload)
        assert r1.status_code == 200
        assert r2.status_code == 200

        d1 = r1.json()
        assert d1 == r2.json()  # Deterministic for identical seed
        assert len(d1["days"]) == 90
        assert len(d1["ppo_price"]) == 90
        assert len(d1["ppo_cum_margin"]) == 90
        assert len(d1["ppo_inventory"]) == 90
        assert 0.0 <= d1["sell_through_pct"] <= 100.0


def test_shopify_endpoints_and_flash_sale_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /shopify/products, /config, /simulate-flash-sale (200 then 429), and /history."""
    import sys

    from price_gym.shopify.client import ShopifyClient
    from price_gym.storage.store import StateStore

    app_module = sys.modules["price_gym.api.app"]
    fresh_store = StateStore(table_name=None)
    fresh_shopify = ShopifyClient(store_domain="", admin_token="")
    monkeypatch.setattr(app_module, "get_state_store", lambda: fresh_store)
    monkeypatch.setattr(app_module, "get_shopify_client", lambda: fresh_shopify)

    with TestClient(app) as client:
        # 1. Fetch demo products
        prod_resp = client.get("/shopify/products")
        assert prod_resp.status_code == 200
        prod_data = prod_resp.json()
        assert prod_data["mode"] == "demo"
        assert len(prod_data["products"]) == 3

        # 2. Update guardrail config
        cfg_resp = client.put(
            "/shopify/config",
            json={
                "shadow_mode": True,
                "min_margin_pct": 0.20,
                "max_daily_change_pct": 0.12,
            },
        )
        assert cfg_resp.status_code == 200
        assert client.get("/shopify/config").json()["min_margin_pct"] == pytest.approx(0.20)

        # 3. First flash sale succeeds (200)
        fs1 = client.post("/shopify/simulate-flash-sale", json={"units_decrement": 15})
        assert fs1.status_code == 200
        fs1_data = fs1.json()
        assert fs1_data["after"]["inventory_quantity"] == (
            fs1_data["before"]["inventory_quantity"] - 15
        )
        assert fs1_data["audit_record"]["status"] == "SHADOW_LOGGED"

        # 4. Second immediate flash sale is rate-limited (429)
        fs2 = client.post("/shopify/simulate-flash-sale", json={"units_decrement": 15})
        assert fs2.status_code == 429

        # 5. Audit history contains the logged event
        hist = client.get("/shopify/history").json()
        assert len(hist) == 1
        assert hist[0]["sku"] == fs1_data["before"]["sku"]
