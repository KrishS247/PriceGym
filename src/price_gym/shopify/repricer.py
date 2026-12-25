"""Closed-loop Shopify repricing job and AWS EventBridge Lambda entrypoint."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from price_gym.api.schemas import (
    PricingRequest,
    RepricingAuditRecord,
    ShopifyProduct,
)
from price_gym.shopify.client import ShopifyClient, get_shopify_client
from price_gym.shopify.guardrails import apply_guardrails
from price_gym.storage.store import StateStore, get_state_store

if TYPE_CHECKING:
    from price_gym.api.app import ONNXPricingService

logger = logging.getLogger(__name__)


def reprice_single_product(
    product: ShopifyProduct,
    pricing_service: ONNXPricingService,
    shopify_client: ShopifyClient,
    state_store: StateStore,
    current_day: int = 35,
    episode_days: int = 90,
    inventory_before: int | None = None,
) -> tuple[ShopifyProduct, RepricingAuditRecord]:
    """Run ONNX inference + safety guardrails on one SKU, optionally update Shopify, and log audit."""
    # 1. Convert the Shopify SKU into the exact input schema our ONNX model expects
    req = PricingRequest(
        current_inventory=product.inventory_quantity,
        initial_inventory=product.initial_inventory,
        current_day=current_day,
        episode_days=episode_days,
        prev_price=product.current_price,
        comp_price=product.comp_price,
        rolling_7d_demand=product.rolling_7d_demand,
    )
    prediction = pricing_service.predict_price(req)

    # 2. Fetch current guardrail settings (shadow_mode, min_margin_pct, max_daily_change_pct)
    guardrail_cfg = state_store.get_guardrail_config()

    # 3. Pass the AI's raw price through the safety circuit breakers
    decision = apply_guardrails(
        raw_price=prediction.recommended_price,
        current_price=product.current_price,
        unit_cost=product.unit_cost,
        config=guardrail_cfg,
        min_price=pricing_service.min_price,
        max_price=pricing_service.max_price,
    )

    # 4. Only mutate Shopify if Shadow Mode is turned OFF
    if not guardrail_cfg.shadow_mode:
        shopify_client.update_variant_price(
            product_id=product.product_id,
            variant_id=product.variant_id,
            new_price=decision.final_price,
        )
        updated_product = product.model_copy(
            update={"current_price": decision.final_price}
        )
    else:
        updated_product = product.model_copy()

    # 5. Build and save an immutable audit log entry (UTC ISO-8601 sorts chronologically in DynamoDB)
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    audit = RepricingAuditRecord(
        timestamp=timestamp,
        sku=product.sku,
        product_title=product.title,
        variant_id=product.variant_id,
        old_price=product.current_price,
        raw_recommended_price=decision.raw_price,
        final_price=decision.final_price,
        inventory_before=(
            inventory_before if inventory_before is not None else product.inventory_quantity
        ),
        inventory_after=product.inventory_quantity,
        status=decision.status_if_applied,
        guardrail_notes=decision.notes,
        model_version=pricing_service.model_version,
    )
    state_store.append_audit_record(audit)

    logger.info(
        "Repriced SKU=%s | old=$%.2f -> raw=$%.2f -> final=$%.2f | status=%s",
        product.sku,
        product.current_price,
        decision.raw_price,
        decision.final_price,
        audit.status,
    )
    return updated_product, audit


def run_daily_repricing_job(
    pricing_service: ONNXPricingService | None = None,
    shopify_client: ShopifyClient | None = None,
    state_store: StateStore | None = None,
) -> list[RepricingAuditRecord]:
    """Fetch all catalog products and run the closed-loop repricer across every SKU."""
    # Lazy import avoids circular dependency between api.app and shopify.repricer
    if pricing_service is None:
        from price_gym.api.app import pricing_service as default_pricing_service

        pricing_service = default_pricing_service

    client = shopify_client or get_shopify_client()
    store = state_store or get_state_store()

    products = client.fetch_products()
    records: list[RepricingAuditRecord] = []

    for product in products:
        _, audit = reprice_single_product(
            product=product,
            pricing_service=pricing_service,
            shopify_client=client,
            state_store=store,
        )
        records.append(audit)

    logger.info(
        "Daily repricing complete | mode=%s | processed=%d SKUs",
        client.mode,
        len(records),
    )
    return records


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint triggered on a schedule by Amazon EventBridge."""
    logger.info("EventBridge repricer invoked with event=%s", event)
    client = get_shopify_client()
    records = run_daily_repricing_job(shopify_client=client)
    return {
        "statusCode": 200,
        "mode": client.mode,
        "processed": len(records),
        "records": [r.model_dump() for r in records],
    }