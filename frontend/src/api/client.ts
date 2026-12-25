/**
 * Strictly typed API client for the PriceGym FastAPI + ONNX Runtime backend.
 * Mirrors Pydantic models defined in src/price_gym/api/schemas.py.
 */

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_path: string;
  model_version: string;
}

export interface PricingRequest {
  current_inventory: number;
  initial_inventory: number;
  current_day: number;
  episode_days: number;
  prev_price: number;
  comp_price: number;
  rolling_7d_demand: number;
}

export interface PricingResponse {
  recommended_price: number;
  expected_margin_per_unit: number;
  inference_latency_ms: number;
  model_version: string;
}

export interface SimulateRequest {
  unit_cost: number;
  ref_price: number;
  min_price: number;
  max_price: number;
  initial_inventory: number;
  episode_days: number;
  base_demand: number;
  elasticity: number;
  seed: number;
}

export interface SimulateResponse {
  days: number[];
  ppo_price: number[];
  rule_price: number[];
  comp_price: number[];
  ppo_cum_margin: number[];
  static_cum_margin: number[];
  rule_cum_margin: number[];
  ppo_inventory: number[];
  rule_inventory: number[];
  margin_lift_vs_static_pct: number;
  margin_lift_vs_rule_pct: number;
  sell_through_pct: number;
  ppo_total_margin: number;
  static_total_margin: number;
  rule_total_margin: number;
  model_version: string;
}

export interface GuardrailConfig {
  shadow_mode: boolean;
  min_margin_pct: number;
  max_daily_change_pct: number;
}

export interface ShopifyProduct {
  product_id: string;
  variant_id: string;
  inventory_item_id: string | null;
  title: string;
  sku: string;
  current_price: number;
  unit_cost: number;
  inventory_quantity: number;
  initial_inventory: number;
  rolling_7d_demand: number;
  comp_price: number;
}

export interface ShopifyProductsResponse {
  mode: "live" | "demo";
  store_domain: string | null;
  products: ShopifyProduct[];
}

export interface RepricingAuditRecord {
  timestamp: string;
  sku: string;
  product_title: string;
  variant_id: string;
  old_price: number;
  raw_recommended_price: number;
  final_price: number;
  inventory_before: number;
  inventory_after: number;
  status: "APPLIED" | "SHADOW_LOGGED" | "SKIPPED";
  guardrail_notes: string[];
  model_version: string;
}

export interface FlashSaleRequest {
  sku?: string;
  units_decrement?: number;
}

export interface FlashSaleResponse {
  mode: "live" | "demo";
  before: ShopifyProduct;
  after: ShopifyProduct;
  audit_record: RepricingAuditRecord;
  cooldown_seconds: number;
}

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(
  path: string,
  options?: RequestInit
): Promise<{ data: T; roundTripMs: number }> {
  const t0 = performance.now();
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options?.headers ?? {}),
    },
    ...options,
  });
  const roundTripMs = performance.now() - t0;

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (typeof errBody?.detail === "string") {
        detail = errBody.detail;
      } else if (Array.isArray(errBody?.detail) && errBody.detail[0]?.msg) {
        detail = errBody.detail[0].msg;
      }
    } catch {
      // keep fallback message
    }
    throw new ApiError(response.status, detail);
  }

  const data = (await response.json()) as T;
  return { data, roundTripMs };
}

export const priceGymApi = {
  getHealth: () => requestJson<HealthResponse>("/health"),

  predictPrice: (payload: PricingRequest) =>
    requestJson<PricingResponse>("/predict-price", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  simulate: (payload: SimulateRequest) =>
    requestJson<SimulateResponse>("/simulate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getShopifyProducts: () =>
    requestJson<ShopifyProductsResponse>("/shopify/products"),

  getShopifyConfig: () => requestJson<GuardrailConfig>("/shopify/config"),

  updateShopifyConfig: (config: GuardrailConfig) =>
    requestJson<GuardrailConfig>("/shopify/config", {
      method: "PUT",
      body: JSON.stringify(config),
    }),

  getShopifyHistory: () =>
    requestJson<RepricingAuditRecord[]>("/shopify/history"),

  simulateFlashSale: (payload: FlashSaleRequest = { units_decrement: 15 }) =>
    requestJson<FlashSaleResponse>("/shopify/simulate-flash-sale", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
