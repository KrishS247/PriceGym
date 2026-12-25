"""FastAPI + ONNX Runtime Real-Time E-Commerce Dynamic Pricing Service."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from price_gym.agents.baselines import RuleBasedMarkdownAgent, StaticPriceAgent
from price_gym.api.schemas import (
    FlashSaleRequest,
    FlashSaleResponse,
    GuardrailConfig,
    HealthResponse,
    PricingRequest,
    PricingResponse,
    RepricingAuditRecord,
    ShopifyProductsResponse,
    SimulateRequest,
    SimulateResponse,
)
from price_gym.envs.pricing_env import DynamicPricingEnv, load_yaml_config
from price_gym.shopify.client import get_shopify_client
from price_gym.shopify.repricer import reprice_single_product
from price_gym.storage.store import get_state_store
from price_gym.utils.demand import compute_cyclical_time_features
from price_gym.utils.metrics import compute_margin_lift, run_policy_episode

logger = logging.getLogger(__name__)


class ONNXPricingService:
    """Manages ONNX Runtime inference session, S3 model loading, and observation normalization."""

    def __init__(
        self, model_path: str | Path, config_path: str | Path | None = None
    ) -> None:
        self.model_path = Path(model_path)
        self.model_version: str = "local"
        cfg = load_yaml_config(config_path)
        env_cfg = cfg.get("env", {})
        dem_cfg = cfg.get("demand", {})

        self.min_price = float(env_cfg.get("min_price", 20.0))
        self.max_price = float(env_cfg.get("max_price", 100.0))
        self.unit_cost = float(env_cfg.get("unit_cost", 25.0))
        self.base_demand = float(dem_cfg.get("base_demand", 6.5))
        self.session: ort.InferenceSession | None = None

    def _download_from_s3_if_configured(self) -> None:
        """Download policy.onnx from S3 Model Registry into /tmp on AWS Lambda cold start."""
        bucket = os.environ.get("S3_MODEL_BUCKET", "").strip()
        if not bucket:
            return

        s3_key = os.environ.get("S3_MODEL_KEY", "models/v1/policy.onnx").strip()
        tmp_path = Path("/tmp/policy.onnx")
        self.model_path = tmp_path
        self.model_version = s3_key

        if tmp_path.exists():
            logger.info("Using cached ONNX model from %s (version=%s)", tmp_path, s3_key)
            return

        try:
            import boto3  # type: ignore[import-untyped]

            region = os.environ.get("AWS_REGION", "us-east-1")
            s3 = boto3.client("s3", region_name=region)
            logger.info("Downloading s3://%s/%s -> %s", bucket, s3_key, tmp_path)
            s3.download_file(bucket, s3_key, str(tmp_path))
        except Exception as exc:
            logger.error("Failed to download ONNX model from S3: %s", exc)

    def load(self) -> None:
        """Load the ONNX policy into an ONNX Runtime CPU InferenceSession."""
        self._download_from_s3_if_configured()

        if self.model_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        else:
            self.session = None

    def build_observation(self, req: PricingRequest) -> np.ndarray:
        """Construct the 7-D float32 normalized observation vector matching DynamicPricingEnv."""
        price_span = max(self.max_price - self.min_price, 1e-6)

        inv_ratio = np.clip(
            req.current_inventory / max(req.initial_inventory, 1), 0.0, 1.0
        )
        time_rem_ratio = np.clip(
            (req.episode_days - req.current_day) / max(req.episode_days, 1), 0.0, 1.0
        )
        norm_prev = np.clip((req.prev_price - self.min_price) / price_span, 0.0, 1.0)
        norm_comp = np.clip((req.comp_price - self.min_price) / price_span, 0.0, 1.0)
        sin_t, cos_t = compute_cyclical_time_features(
            req.current_day, req.episode_days
        )
        norm_demand = np.clip(
            req.rolling_7d_demand / max(self.base_demand * 2.0, 1e-6), 0.0, 1.0
        )

        return np.array(
            [
                [
                    inv_ratio,
                    time_rem_ratio,
                    norm_prev,
                    norm_comp,
                    np.clip(sin_t, -1.0, 1.0),
                    np.clip(cos_t, -1.0, 1.0),
                    norm_demand,
                ]
            ],
            dtype=np.float32,
        )

    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        """Run raw ONNX inference for a single 1-D (7,) observation vector."""
        if self.session is None:
            self.load()
        if self.session is None:
            raise HTTPException(
                status_code=503,
                detail=f"ONNX policy not found at {self.model_path}. Run scripts/export_onnx.py first.",
            )
        batch = np.asarray(obs, dtype=np.float32).reshape(1, 7)
        action_out = np.asarray(
            self.session.run(["action"], {"obs": batch})[0], dtype=np.float32
        )
        return np.clip(action_out[0], -1.0, 1.0).astype(np.float32)

    def predict_price(self, req: PricingRequest) -> PricingResponse:
        """Run sub-millisecond ONNX inference and return recommended price & unit margin."""
        if self.session is None:
            self.load()
        if self.session is None:
            raise HTTPException(
                status_code=503,
                detail=f"ONNX policy not found at {self.model_path}. Run scripts/export_onnx.py first.",
            )

        t0 = time.perf_counter()
        obs = self.build_observation(req)
        action_out = np.asarray(
            self.session.run(["action"], {"obs": obs})[0], dtype=np.float32
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_act = float(np.clip(action_out[0, 0], -1.0, 1.0))
        norm_act = 0.5 * (raw_act + 1.0)
        rec_price = float(
            np.clip(
                self.min_price + norm_act * (self.max_price - self.min_price),
                self.min_price,
                self.max_price,
            )
        )
        margin_per_unit = rec_price - self.unit_cost

        return PricingResponse(
            recommended_price=round(rec_price, 2),
            expected_margin_per_unit=round(margin_per_unit, 2),
            inference_latency_ms=round(latency_ms, 4),
            model_version=self.model_version,
        )


def _default_onnx_path() -> Path:
    env_override = os.environ.get("PRICEGYM_ONNX_PATH")
    if env_override:
        return Path(env_override)
    return Path(__file__).resolve().parents[3] / "artifacts" / "models" / "policy.onnx"


pricing_service = ONNXPricingService(model_path=_default_onnx_path())


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ONNX Runtime session on FastAPI startup."""
    if not os.environ.get("S3_MODEL_BUCKET"):
        if os.environ.get("PRICEGYM_ONNX_PATH") or not pricing_service.model_path.exists():
            pricing_service.model_path = _default_onnx_path()
    if pricing_service.session is None:
        pricing_service.load()
    yield


app = FastAPI(
    title="PriceGym Real-Time Dynamic Pricing API",
    description="Low-latency e-commerce dynamic pricing powered by ONNX Runtime.",
    version="0.2.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> dict[str, Any]:
    """Return service and ONNX model health status."""
    if pricing_service.session is None:
        pricing_service.load()
    return {
        "status": "ok" if pricing_service.session is not None else "degraded",
        "model_loaded": pricing_service.session is not None,
        "model_path": str(pricing_service.model_path),
        "model_version": pricing_service.model_version,
    }


@app.post("/predict-price", response_model=PricingResponse)
def predict_price(request: PricingRequest) -> PricingResponse:
    """Compute real-time price recommendation for a SKU state."""
    return pricing_service.predict_price(request)


@app.post("/simulate", response_model=SimulateResponse)
def simulate_season(request: SimulateRequest) -> SimulateResponse:
    """Run a deterministic 90-day comparative backtest (ONNX PPO vs Static vs Rule-Based)."""
    custom_cfg: dict[str, Any] = {
        "env": {
            "episode_days": request.episode_days,
            "initial_inventory": request.initial_inventory,
            "min_price": request.min_price,
            "max_price": request.max_price,
            "ref_price": request.ref_price,
            "unit_cost": request.unit_cost,
        },
        "demand": {
            "base_demand": request.base_demand,
            "elasticity": request.elasticity,
        },
    }
    env = DynamicPricingEnv(config=custom_cfg)

    static_agent = StaticPriceAgent(
        min_price=request.min_price,
        max_price=request.max_price,
        ref_price=request.ref_price,
    )
    rule_agent = RuleBasedMarkdownAgent(
        min_price=request.min_price,
        max_price=request.max_price,
        ref_price=request.ref_price,
    )

    ppo_trace = run_policy_episode(
        env, lambda obs, _info: pricing_service.predict_action(obs), seed=request.seed
    )
    static_trace = run_policy_episode(
        env, lambda obs, info: static_agent.predict(obs, info), seed=request.seed
    )
    rule_trace = run_policy_episode(
        env, lambda obs, info: rule_agent.predict(obs, info), seed=request.seed
    )

    lift_vs_static = compute_margin_lift(ppo_trace.total_margin, static_trace.total_margin)
    lift_vs_rule = compute_margin_lift(ppo_trace.total_margin, rule_trace.total_margin)

    return SimulateResponse(
        days=list(range(1, request.episode_days + 1)),
        ppo_price=[round(float(x), 2) for x in ppo_trace.daily_prices],
        rule_price=[round(float(x), 2) for x in rule_trace.daily_prices],
        comp_price=[round(float(x), 2) for x in ppo_trace.daily_comp_prices],
        ppo_cum_margin=[round(float(x), 2) for x in ppo_trace.cumulative_margins],
        static_cum_margin=[round(float(x), 2) for x in static_trace.cumulative_margins],
        rule_cum_margin=[round(float(x), 2) for x in rule_trace.cumulative_margins],
        ppo_inventory=[int(x) for x in ppo_trace.daily_inventories],
        rule_inventory=[int(x) for x in rule_trace.daily_inventories],
        margin_lift_vs_static_pct=round(lift_vs_static, 2),
        margin_lift_vs_rule_pct=round(lift_vs_rule, 2),
        sell_through_pct=round(ppo_trace.sell_through_rate, 2),
        ppo_total_margin=round(ppo_trace.total_margin, 2),
        static_total_margin=round(static_trace.total_margin, 2),
        rule_total_margin=round(rule_trace.total_margin, 2),
        model_version=pricing_service.model_version,
    )


@app.get("/shopify/products", response_model=ShopifyProductsResponse)
def list_shopify_products() -> ShopifyProductsResponse:
    """Fetch live Shopify Dev Store products (or safe demo catalog if unconfigured)."""
    client = get_shopify_client()
    products = client.fetch_products()
    return ShopifyProductsResponse(
        mode=client.mode,
        store_domain=client.store_domain,
        products=products,
    )


@app.get("/shopify/config", response_model=GuardrailConfig)
def get_shopify_config() -> GuardrailConfig:
    """Return current pricing guardrail settings from DynamoDB / local store."""
    return get_state_store().get_guardrail_config()


@app.put("/shopify/config", response_model=GuardrailConfig)
def update_shopify_config(config: GuardrailConfig) -> GuardrailConfig:
    """Persist updated pricing guardrail settings."""
    return get_state_store().save_guardrail_config(config)


@app.get("/shopify/history", response_model=list[RepricingAuditRecord])
def get_shopify_history() -> list[RepricingAuditRecord]:
    """Return the latest 50 repricing audit records (newest first)."""
    return get_state_store().list_audit_records(limit=50)


@app.post("/shopify/simulate-flash-sale", response_model=FlashSaleResponse)
def simulate_flash_sale(
    request: FlashSaleRequest | None = None,
) -> FlashSaleResponse:
    """Decrement a SKU's inventory, immediately run ONNX repricing with guardrails, and log audit."""
    req = request or FlashSaleRequest()
    store = get_state_store()
    client = get_shopify_client()

    allowed, retry_after = store.check_and_update_flash_sale_cooldown(
        cooldown_seconds=30
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Flash sale is rate-limited globally. Retry in {retry_after:.1f}s.",
        )

    before, decremented = client.adjust_inventory(
        sku=req.sku, delta=-req.units_decrement
    )
    after, audit_record = reprice_single_product(
        product=decremented,
        pricing_service=pricing_service,
        shopify_client=client,
        state_store=store,
        inventory_before=before.inventory_quantity,
    )

    return FlashSaleResponse(
        mode=client.mode,
        before=before,
        after=after,
        audit_record=audit_record,
        cooldown_seconds=30,
    )

handler: Any = None
try:
    from mangum import Mangum  # type: ignore[import-untyped]

    handler = Mangum(app, lifespan="auto")
except ImportError:
    handler = None
