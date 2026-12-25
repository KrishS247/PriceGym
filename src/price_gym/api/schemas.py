"""Pydantic request and response schemas for the PriceGym API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class PricingRequest(BaseModel):
    """Input payload representing current SKU inventory, market, and time state."""

    current_inventory: int = Field(..., ge=0, description="Remaining units in stock.")
    initial_inventory: int = Field(
        500, gt=0, description="Initial seasonal stock allocation."
    )
    current_day: int = Field(
        ..., ge=0, description="Current day index in the selling season."
    )
    episode_days: int = Field(
        90, gt=0, description="Total days in the selling season."
    )
    prev_price: float = Field(..., gt=0.0, description="Previous day's SKU price ($).")
    comp_price: float = Field(
        ..., gt=0.0, description="Competitor's current SKU price ($)."
    )
    rolling_7d_demand: float = Field(
        ..., ge=0.0, description="7-day rolling average daily units sold."
    )


class PricingResponse(BaseModel):
    """Real-time pricing recommendation and telemetry response."""

    recommended_price: float
    expected_margin_per_unit: float
    inference_latency_ms: float
    model_version: str = "local"


class HealthResponse(BaseModel):
    """Service and ONNX Runtime model health status."""

    status: str
    model_loaded: bool
    model_path: str
    model_version: str = "local"


class SimulateRequest(BaseModel):
    """Custom SKU economics parameters for a 90-day comparative backtest."""

    unit_cost: float = Field(25.0, gt=0.0, description="Landed unit cost ($).")
    ref_price: float = Field(60.0, gt=0.0, description="Reference / MSRP price ($).")
    min_price: float = Field(20.0, gt=0.0, description="Minimum allowed price ($).")
    max_price: float = Field(100.0, gt=0.0, description="Maximum allowed price ($).")
    initial_inventory: int = Field(500, gt=0, le=10_000, description="Initial stock.")
    episode_days: int = Field(90, ge=7, le=365, description="Selling horizon in days.")
    base_demand: float = Field(
        6.5, gt=0.0, le=500.0, description="Expected daily demand at reference price."
    )
    elasticity: float = Field(
        1.85, gt=0.0, le=10.0, description="Own-price elasticity of demand."
    )
    seed: int = Field(42, ge=0, description="Deterministic RNG seed for the episode.")

    @model_validator(mode="after")
    def validate_price_bounds(self) -> SimulateRequest:
        if self.min_price >= self.max_price:
            raise ValueError("min_price must be strictly less than max_price.")
        if not (self.min_price <= self.ref_price <= self.max_price):
            raise ValueError("ref_price must lie within [min_price, max_price].")
        return self


class SimulateResponse(BaseModel):
    """Day-by-day trajectories and KPI summary from a comparative backtest."""

    days: list[int]
    ppo_price: list[float]
    rule_price: list[float]
    comp_price: list[float]
    ppo_cum_margin: list[float]
    static_cum_margin: list[float]
    rule_cum_margin: list[float]
    ppo_inventory: list[int]
    rule_inventory: list[int]
    margin_lift_vs_static_pct: float
    margin_lift_vs_rule_pct: float
    sell_through_pct: float
    ppo_total_margin: float
    static_total_margin: float
    rule_total_margin: float
    model_version: str = "local"


class GuardrailConfig(BaseModel):
    """Production safety guardrails for automated Shopify repricing."""

    shadow_mode: bool = Field(
        True,
        description="When true, log recommendations without mutating live Shopify prices.",
    )
    min_margin_pct: float = Field(
        0.15,
        ge=0.0,
        le=2.0,
        description="Minimum gross margin floor above unit cost (e.g. 0.15 = 15%).",
    )
    max_daily_change_pct: float = Field(
        0.15,
        gt=0.0,
        le=1.0,
        description="Maximum allowed daily price swing (+/- percentage of current price).",
    )


class ShopifyProduct(BaseModel):
    """Normalized Shopify SKU / product variant representation."""

    product_id: str
    variant_id: str
    inventory_item_id: str | None = None
    title: str
    sku: str
    current_price: float
    unit_cost: float
    inventory_quantity: int
    initial_inventory: int = 500
    rolling_7d_demand: float = 6.5
    comp_price: float = 60.0


class ShopifyProductsResponse(BaseModel):
    """Response payload for GET /shopify/products."""

    mode: Literal["live", "demo"]
    store_domain: str | None = None
    products: list[ShopifyProduct]


class RepricingAuditRecord(BaseModel):
    """Immutable audit log entry for every repricing decision."""

    timestamp: str
    sku: str
    product_title: str
    variant_id: str
    old_price: float
    raw_recommended_price: float
    final_price: float
    inventory_before: int
    inventory_after: int
    status: Literal["APPLIED", "SHADOW_LOGGED", "SKIPPED"]
    guardrail_notes: list[str] = Field(default_factory=list)
    model_version: str = "local"


class FlashSaleRequest(BaseModel):
    """Optional parameters for triggering a simulated flash sale."""

    sku: str | None = Field(
        default=None, description="Target SKU to decrement; defaults to first demo SKU."
    )
    units_decrement: int = Field(
        15, ge=1, le=100, description="Inventory units to remove during the flash sale."
    )


class FlashSaleResponse(BaseModel):
    """Before/after snapshot returned by POST /shopify/simulate-flash-sale."""

    mode: Literal["live", "demo"]
    before: ShopifyProduct
    after: ShopifyProduct
    audit_record: RepricingAuditRecord
    cooldown_seconds: int = 30
