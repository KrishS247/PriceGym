"""Unit tests for the StateStore (in-memory fallback and DynamoDB helpers)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from price_gym.api.schemas import GuardrailConfig, RepricingAuditRecord, SimulateRequest
from price_gym.storage.store import StateStore, _from_dynamodb, _to_dynamodb


def test_guardrail_config_roundtrip_in_memory() -> None:
    """Verify default guardrail config and updates persist in memory."""
    store = StateStore(table_name=None)
    assert store.backend == "memory"

    default_cfg = store.get_guardrail_config()
    assert default_cfg.shadow_mode is True
    assert default_cfg.min_margin_pct == pytest.approx(0.15)
    assert default_cfg.max_daily_change_pct == pytest.approx(0.15)

    updated = GuardrailConfig(
        shadow_mode=False, min_margin_pct=0.25, max_daily_change_pct=0.10
    )
    store.save_guardrail_config(updated)

    loaded = store.get_guardrail_config()
    assert loaded.shadow_mode is False
    assert loaded.min_margin_pct == pytest.approx(0.25)
    assert loaded.max_daily_change_pct == pytest.approx(0.10)


def test_audit_records_newest_first_and_limit() -> None:
    """Verify audit logs are returned newest-first and capped to the requested limit."""
    store = StateStore(table_name=None)

    for i in range(60):
        rec = RepricingAuditRecord(
            timestamp=f"2026-12-25T12:{i:02d}:00Z",
            sku="SKU-001",
            product_title="Winter Parka",
            variant_id="gid://shopify/ProductVariant/1",
            old_price=60.0,
            raw_recommended_price=65.0,
            final_price=64.5,
            inventory_before=300 - i,
            inventory_after=300 - i,
            status="SHADOW_LOGGED",
            guardrail_notes=["Shadow mode active"],
            model_version="v1",
        )
        store.append_audit_record(rec)

    latest = store.list_audit_records(limit=50)
    assert len(latest) == 50
    assert latest[0].timestamp == "2026-12-25T12:59:00Z"
    assert latest[-1].timestamp == "2026-12-25T12:10:00Z"


def test_flash_sale_rate_limiter_cooldown() -> None:
    """Verify global 30-second flash-sale rate limit blocks rapid calls."""
    store = StateStore(table_name=None)

    allowed1, retry1 = store.check_and_update_flash_sale_cooldown(
        cooldown_seconds=30, now=1000.0
    )
    assert allowed1 is True
    assert retry1 == 0.0

    # 10 seconds later -> blocked with 20s remaining
    allowed2, retry2 = store.check_and_update_flash_sale_cooldown(
        cooldown_seconds=30, now=1010.0
    )
    assert allowed2 is False
    assert retry2 == pytest.approx(20.0, abs=1e-2)

    # 31 seconds after initial call -> allowed again
    allowed3, retry3 = store.check_and_update_flash_sale_cooldown(
        cooldown_seconds=30, now=1031.0
    )
    assert allowed3 is True
    assert retry3 == 0.0


def test_dynamodb_decimal_conversion() -> None:
    """Verify float <-> Decimal recursive conversion preserves structure."""
    raw = {"price": 62.5, "nested": [{"margin": 0.15, "count": 5}]}
    converted = _to_dynamodb(raw)
    assert isinstance(converted["price"], Decimal)
    assert isinstance(converted["nested"][0]["margin"], Decimal)

    restored = _from_dynamodb(converted)
    assert restored == raw
    assert isinstance(restored["nested"][0]["count"], int)


def test_simulate_request_price_bound_validation() -> None:
    """Verify SimulateRequest rejects invalid price bounds."""
    with pytest.raises(ValueError, match="min_price"):
        SimulateRequest(min_price=100.0, max_price=50.0, ref_price=60.0)

    with pytest.raises(ValueError, match="ref_price"):
        SimulateRequest(min_price=20.0, max_price=100.0, ref_price=120.0)
