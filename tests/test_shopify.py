"""Unit tests for Shopify GraphQL client and pricing safety guardrails."""

from __future__ import annotations

import httpx
import pytest

from price_gym.api.schemas import GuardrailConfig
from price_gym.shopify.client import ShopifyClient
from price_gym.shopify.guardrails import apply_guardrails


def test_guardrails_within_bounds_and_live_mode() -> None:
    """Verify valid price inside bounds passes unmodified when shadow_mode=False."""
    cfg = GuardrailConfig(shadow_mode=False, min_margin_pct=0.15, max_daily_change_pct=0.15)
    decision = apply_guardrails(
        raw_price=64.0,
        current_price=60.0,
        unit_cost=25.0,
        config=cfg,
    )
    assert decision.final_price == pytest.approx(64.0)
    assert decision.clamped is False
    assert decision.status_if_applied == "APPLIED"
    assert decision.notes == []


def test_guardrails_clamps_upward_and_downward_daily_swing() -> None:
    """Verify max_daily_change_pct circuit breaker clamps extreme single-day jumps."""
    cfg = GuardrailConfig(shadow_mode=False, min_margin_pct=0.15, max_daily_change_pct=0.10)

    up_decision = apply_guardrails(
        raw_price=95.0,
        current_price=60.0,
        unit_cost=25.0,
        config=cfg,
    )
    assert up_decision.final_price == pytest.approx(66.0)
    assert up_decision.clamped is True
    assert any("upward swing" in n for n in up_decision.notes)

    down_decision = apply_guardrails(
        raw_price=35.0,
        current_price=60.0,
        unit_cost=25.0,
        config=cfg,
    )
    assert down_decision.final_price == pytest.approx(54.0)
    assert down_decision.clamped is True
    assert any("downward swing" in n for n in down_decision.notes)


def test_guardrails_enforces_hard_min_margin_floor() -> None:
    """Verify min-margin floor prevents selling below unit_cost * (1 + min_margin_pct)."""
    cfg = GuardrailConfig(shadow_mode=True, min_margin_pct=0.20, max_daily_change_pct=0.50)
    # unit_cost=30 -> 20% margin floor = $36.00
    decision = apply_guardrails(
        raw_price=24.0,
        current_price=40.0,
        unit_cost=30.0,
        config=cfg,
    )
    assert decision.final_price == pytest.approx(36.0)
    assert decision.clamped is True
    assert decision.status_if_applied == "SHADOW_LOGGED"
    assert any("min-margin floor" in n for n in decision.notes)
    assert any("Shadow mode active" in n for n in decision.notes)


def test_shopify_client_demo_mode_operations() -> None:
    """Verify ShopifyClient falls back to demo mode cleanly without credentials."""
    client = ShopifyClient(store_domain="", admin_token="")
    assert client.mode == "demo"

    products = client.fetch_products()
    assert len(products) == 3
    first = products[0]

    # Update price in demo mode
    res = client.update_variant_price(first.product_id, first.variant_id, 68.50)
    assert res["price"] == "68.50"
    assert client.fetch_products()[0].current_price == pytest.approx(68.50)

    # Adjust inventory in demo mode
    before, after = client.adjust_inventory(sku=first.sku, delta=-15)
    assert after.inventory_quantity == before.inventory_quantity - 15


def test_shopify_client_live_graphql_mocked() -> None:
    """Verify live Shopify GraphQL product fetch and bulk price update with mocked HTTP."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-Shopify-Access-Token"] == "shpat_test_token"
        body = request.read().decode("utf-8")
        if "GetProducts" in body:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "products": {
                            "edges": [
                                {
                                    "node": {
                                        "id": "gid://shopify/Product/99",
                                        "title": "Cloud Parka",
                                        "variants": {
                                            "edges": [
                                                {
                                                    "node": {
                                                        "id": "gid://shopify/ProductVariant/199",
                                                        "sku": "CLOUD-01",
                                                        "price": "72.00",
                                                        "inventoryQuantity": 140,
                                                        "inventoryItem": {
                                                            "id": "gid://shopify/InventoryItem/299",
                                                            "unitCost": {"amount": "28.00"},
                                                        },
                                                    }
                                                }
                                            ]
                                        },
                                    }
                                }
                            ]
                        }
                    }
                },
            )
        if "ProductVariantsBulkUpdate" in body:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "productVariantsBulkUpdate": {
                            "productVariants": [
                                {"id": "gid://shopify/ProductVariant/199", "price": "75.25"}
                            ],
                            "userErrors": [],
                        }
                    }
                },
            )
        return httpx.Response(400, json={"errors": [{"message": "Unexpected query"}]})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = ShopifyClient(
            store_domain="pricegym-dev.myshopify.com",
            admin_token="shpat_test_token",
            http_client=http_client,
        )
        assert client.mode == "live"

        products = client.fetch_products()
        assert len(products) == 1
        assert products[0].sku == "CLOUD-01"
        assert products[0].unit_cost == pytest.approx(28.00)
        assert products[0].inventory_quantity == 140

        result = client.update_variant_price(
            products[0].product_id, products[0].variant_id, 75.25
        )
        assert result["productVariants"][0]["price"] == "75.25"

def test_reprice_single_product_shadow_vs_live(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify shadow_mode skips Shopify mutation while live mode applies the guarded price."""
    from price_gym.api.schemas import PricingResponse
    from price_gym.shopify.repricer import reprice_single_product
    from price_gym.storage.store import StateStore

    class _StubPricingService:
        min_price = 20.0
        max_price = 100.0
        model_version = "test-v1"

        def predict_price(self, _req: object) -> PricingResponse:
            return PricingResponse(
                recommended_price=68.0,
                expected_margin_per_unit=43.0,
                inference_latency_ms=0.02,
                model_version="test-v1",
            )

    client = ShopifyClient(store_domain="", admin_token="")
    store = StateStore(table_name=None)
    sku = client.fetch_products()[0]
    original_price = sku.current_price

    # Shadow mode ON (default): price must NOT change on Shopify
    updated_shadow, audit_shadow = reprice_single_product(
        product=sku,
        pricing_service=_StubPricingService(),  # type: ignore[arg-type]
        shopify_client=client,
        state_store=store,
    )
    assert audit_shadow.status == "SHADOW_LOGGED"
    assert updated_shadow.current_price == pytest.approx(original_price)
    assert client.fetch_products()[0].current_price == pytest.approx(original_price)

    # Shadow mode OFF: price MUST update on Shopify
    store.save_guardrail_config(
        GuardrailConfig(shadow_mode=False, min_margin_pct=0.15, max_daily_change_pct=0.20)
    )
    updated_live, audit_live = reprice_single_product(
        product=sku,
        pricing_service=_StubPricingService(),  # type: ignore[arg-type]
        shopify_client=client,
        state_store=store,
    )
    assert audit_live.status == "APPLIED"
    assert updated_live.current_price == pytest.approx(68.0)
    assert client.fetch_products()[0].current_price == pytest.approx(68.0)


def test_repricer_lambda_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify EventBridge lambda_handler processes all catalog SKUs and returns 200."""
    from price_gym.shopify import repricer
    from price_gym.storage.store import StateStore

    fresh_client = ShopifyClient(store_domain="", admin_token="")
    fresh_store = StateStore(table_name=None)
    monkeypatch.setattr(repricer, "get_shopify_client", lambda: fresh_client)
    monkeypatch.setattr(repricer, "get_state_store", lambda: fresh_store)

    result = repricer.lambda_handler({"source": "aws.events"}, None)
    assert result["statusCode"] == 200
    assert result["mode"] == "demo"
    assert result["processed"] == 3
    assert len(fresh_store.list_audit_records()) == 3


def test_shopify_client_oauth_client_credentials_exchange() -> None:
    """Verify Dev Dashboard Client ID + Secret automatically fetches and caches a 24h token."""
    oauth_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal oauth_calls
        if str(request.url).endswith("/admin/oauth/access_token"):
            oauth_calls += 1
            return httpx.Response(
                200,
                json={"access_token": "shpua_fresh_token", "expires_in": 86400},
            )
        assert request.headers["X-Shopify-Access-Token"] == "shpua_fresh_token"
        return httpx.Response(200, json={"data": {"products": {"edges": []}}})

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = ShopifyClient(
            store_domain="pricegym-apscgoym.myshopify.com",
            client_id="my_client_id",
            client_secret="my_client_secret",
            http_client=http_client,
        )
        assert client.mode == "live"
        assert client.fetch_products() == []
        assert client.fetch_products() == []
        # Token should be cached across both calls
        assert oauth_calls == 1
