import { RotateCcw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  type PricingRequest,
  type PricingResponse,
  priceGymApi,
} from "../api/client";

const INITIAL_INVENTORY = 500;
const EPISODE_DAYS = 90;
const UNIT_COST = 25;
const MIN_PRICE = 20;
const MAX_PRICE = 100;

interface SandboxState {
  currentInventory: number;
  daysRemaining: number;
  prevPrice: number;
  compPrice: number;
  rollingDemand: number;
}

const DEFAULT_STATE: SandboxState = {
  currentInventory: 310,
  daysRemaining: 55,
  prevPrice: 60.0,
  compPrice: 60.0,
  rollingDemand: 6.5,
};

const SCENARIOS: { label: string; state: SandboxState }[] = [
  {
    label: "Mid-season baseline",
    state: DEFAULT_STATE,
  },
  {
    label: "Competitor promo ($46)",
    state: {
      currentInventory: 290,
      daysRemaining: 50,
      prevPrice: 62.0,
      compPrice: 46.0,
      rollingDemand: 5.2,
    },
  },
  {
    label: "Low stock scarcity",
    state: {
      currentInventory: 65,
      daysRemaining: 42,
      prevPrice: 66.0,
      compPrice: 61.5,
      rollingDemand: 8.8,
    },
  },
  {
    label: "Late-season surplus",
    state: {
      currentInventory: 210,
      daysRemaining: 14,
      prevPrice: 58.0,
      compPrice: 57.0,
      rollingDemand: 3.4,
    },
  },
];

function pctPosition(price: number): number {
  return Math.max(
    0,
    Math.min(100, ((price - MIN_PRICE) / (MAX_PRICE - MIN_PRICE)) * 100)
  );
}

export function SandboxTab() {
  const [inputs, setInputs] = useState<SandboxState>(DEFAULT_STATE);
  const [result, setResult] = useState<PricingResponse | null>(null);
  const [roundTripMs, setRoundTripMs] = useState<number | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const reqSeqRef = useRef(0);

  useEffect(() => {
    const seq = ++reqSeqRef.current;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      const payload: PricingRequest = {
        current_inventory: inputs.currentInventory,
        initial_inventory: INITIAL_INVENTORY,
        current_day: EPISODE_DAYS - inputs.daysRemaining,
        episode_days: EPISODE_DAYS,
        prev_price: inputs.prevPrice,
        comp_price: inputs.compPrice,
        rolling_7d_demand: inputs.rollingDemand,
      };

      try {
        const { data, roundTripMs: rt } =
          await priceGymApi.predictPrice(payload);
        if (seq === reqSeqRef.current) {
          setResult(data);
          setRoundTripMs(rt);
          setError(null);
        }
      } catch (err) {
        if (seq === reqSeqRef.current) {
          setError(
            err instanceof ApiError
              ? err.detail
              : "Could not reach /predict-price."
          );
        }
      } finally {
        if (seq === reqSeqRef.current) {
          setLoading(false);
        }
      }
    }, 85);

    return () => window.clearTimeout(timer);
  }, [inputs]);

  const invRatio = inputs.currentInventory / INITIAL_INVENTORY;
  const timeRatio = inputs.daysRemaining / EPISODE_DAYS;
  const pacingGap = invRatio - timeRatio;

  const pacingLabel =
    pacingGap > 0.08
      ? "Surplus stock"
      : pacingGap < -0.08
        ? "Tight inventory"
        : "On pace";

  const recPrice = result?.recommended_price ?? null;
  const deltaPrev = recPrice !== null ? recPrice - inputs.prevPrice : null;
  const deltaComp = recPrice !== null ? recPrice - inputs.compPrice : null;
  const grossMarginPct =
    recPrice !== null && recPrice > 0
      ? ((recPrice - UNIT_COST) / recPrice) * 100
      : null;

  return (
    <div className="space-y-6">
      {/* Section intro & scenario presets */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">
            Live Inference Sandbox
          </h1>
          <p className="mt-0.5 text-sm" style={{ color: "var(--text-secondary)" }}>
            Adjust SKU state to query the exported ONNX PPO policy in real time.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {SCENARIOS.map((preset) => (
            <button
              key={preset.label}
              type="button"
              onClick={() => setInputs(preset.state)}
              className="rounded-md border px-2.5 py-1 text-xs transition-colors cursor-pointer"
              style={{
                backgroundColor: "var(--bg-surface)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-secondary)",
              }}
            >
              {preset.label}
            </button>
          ))}
        </div>
      </div>

      {/* Main 12-column pricing desk */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Controls (7 cols) */}
        <div
          className="rounded-lg border p-6 lg:col-span-7"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div className="mb-5 flex items-center justify-between">
            <h2 className="text-sm font-semibold">SKU & Market State</h2>
            <button
              type="button"
              onClick={() => setInputs(DEFAULT_STATE)}
              className="inline-flex items-center gap-1.5 text-xs transition-colors cursor-pointer"
              style={{ color: "var(--text-muted)" }}
            >
              <RotateCcw size={12} />
              Reset
            </button>
          </div>

          <div className="space-y-5">
            {/* Slider 1: Inventory */}
            <div>
              <div className="mb-2 flex items-baseline justify-between text-sm">
                <label htmlFor="slider-inventory" className="font-medium">
                  Current inventory
                </label>
                <div className="font-mono-num flex items-baseline gap-2">
                  <span className="font-semibold">
                    {inputs.currentInventory}
                  </span>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    / {INITIAL_INVENTORY} units ({Math.round(invRatio * 100)}%)
                  </span>
                </div>
              </div>
              <input
                id="slider-inventory"
                type="range"
                min={0}
                max={INITIAL_INVENTORY}
                step={5}
                value={inputs.currentInventory}
                onChange={(e) =>
                  setInputs((s) => ({
                    ...s,
                    currentInventory: Number(e.target.value),
                  }))
                }
              />
            </div>

            {/* Slider 2: Days remaining */}
            <div>
              <div className="mb-2 flex items-baseline justify-between text-sm">
                <label htmlFor="slider-days" className="font-medium">
                  Days remaining in season
                </label>
                <div className="font-mono-num flex items-baseline gap-2">
                  <span className="font-semibold">{inputs.daysRemaining}d</span>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    day {EPISODE_DAYS - inputs.daysRemaining} of {EPISODE_DAYS}
                  </span>
                </div>
              </div>
              <input
                id="slider-days"
                type="range"
                min={1}
                max={EPISODE_DAYS}
                step={1}
                value={inputs.daysRemaining}
                onChange={(e) =>
                  setInputs((s) => ({
                    ...s,
                    daysRemaining: Number(e.target.value),
                  }))
                }
              />
            </div>

            {/* Slider 3: Previous price */}
            <div>
              <div className="mb-2 flex items-baseline justify-between text-sm">
                <label htmlFor="slider-prev-price" className="font-medium">
                  Previous day price
                </label>
                <span className="font-mono-num font-semibold">
                  ${inputs.prevPrice.toFixed(2)}
                </span>
              </div>
              <input
                id="slider-prev-price"
                type="range"
                min={MIN_PRICE}
                max={MAX_PRICE}
                step={0.5}
                value={inputs.prevPrice}
                onChange={(e) =>
                  setInputs((s) => ({
                    ...s,
                    prevPrice: Number(e.target.value),
                  }))
                }
              />
            </div>

            {/* Slider 4: Competitor price */}
            <div>
              <div className="mb-2 flex items-baseline justify-between text-sm">
                <label htmlFor="slider-comp-price" className="font-medium">
                  Competitor price
                </label>
                <span className="font-mono-num font-semibold">
                  ${inputs.compPrice.toFixed(2)}
                </span>
              </div>
              <input
                id="slider-comp-price"
                type="range"
                min={MIN_PRICE}
                max={MAX_PRICE}
                step={0.5}
                value={inputs.compPrice}
                onChange={(e) =>
                  setInputs((s) => ({
                    ...s,
                    compPrice: Number(e.target.value),
                  }))
                }
              />
            </div>

            {/* Slider 5: Rolling 7-day demand */}
            <div>
              <div className="mb-2 flex items-baseline justify-between text-sm">
                <label htmlFor="slider-demand" className="font-medium">
                  7-day sales velocity
                </label>
                <div className="font-mono-num flex items-baseline gap-1.5">
                  <span className="font-semibold">
                    {inputs.rollingDemand.toFixed(1)}
                  </span>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                    units / day
                  </span>
                </div>
              </div>
              <input
                id="slider-demand"
                type="range"
                min={0}
                max={15}
                step={0.1}
                value={inputs.rollingDemand}
                onChange={(e) =>
                  setInputs((s) => ({
                    ...s,
                    rollingDemand: Number(e.target.value),
                  }))
                }
              />
            </div>
          </div>
        </div>

        {/* Right: Policy Output Card (5 cols) */}
        <div
          className="flex flex-col justify-between rounded-lg border p-6 lg:col-span-5"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div>
            <div className="flex items-center justify-between">
              <span
                className="text-xs font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                Recommended Price
              </span>
              <span
                className="font-mono-num rounded border px-2 py-0.5 text-[11px]"
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-muted)",
                }}
              >
                {result ? result.model_version : "—"}
              </span>
            </div>

            {error ? (
              <div
                className="mt-4 rounded-md border px-3 py-2.5 text-sm"
                style={{
                  backgroundColor: "var(--danger-soft)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--danger)",
                }}
              >
                {error}
              </div>
            ) : (
              <>
                {/* Primary focal readout */}
                <div className="mt-3 flex items-baseline gap-3">
                  <span
                    className="font-mono-num text-4xl font-semibold tracking-tight transition-opacity"
                    style={{ opacity: loading ? 0.65 : 1 }}
                  >
                    {recPrice !== null ? `$${recPrice.toFixed(2)}` : "—"}
                  </span>

                  {deltaPrev !== null && (
                    <span
                      className="font-mono-num text-sm font-medium"
                      style={{
                        color:
                          deltaPrev >= 0 ? "var(--accent)" : "var(--warn)",
                      }}
                    >
                      {deltaPrev >= 0 ? "+" : ""}
                      {deltaPrev.toFixed(2)} vs. prev
                    </span>
                  )}
                </div>

                {deltaComp !== null && (
                  <p
                    className="mt-1 text-xs font-mono-num"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {deltaComp >= 0 ? "+" : ""}
                    ${deltaComp.toFixed(2)} vs. competitor ($
                    {inputs.compPrice.toFixed(2)})
                  </p>
                )}

                {/* Price positioning spectrum */}
                <div className="mt-6">
                  <div
                    className="mb-1.5 flex justify-between text-[11px] font-mono-num"
                    style={{ color: "var(--text-muted)" }}
                  >
                    <span>Floor ${MIN_PRICE}</span>
                    <span>Cost ${UNIT_COST}</span>
                    <span>Ceiling ${MAX_PRICE}</span>
                  </div>
                  <div
                    className="relative h-2.5 w-full rounded-full"
                    style={{ backgroundColor: "var(--bg-subtle)" }}
                  >
                    {/* Unit cost marker */}
                    <div
                      className="absolute top-0 bottom-0 w-px"
                      style={{
                        left: `${pctPosition(UNIT_COST)}%`,
                        backgroundColor: "var(--border-strong)",
                      }}
                      title={`Unit cost: $${UNIT_COST}`}
                    />
                    {/* Competitor marker */}
                    <div
                      className="absolute top-1/2 h-3 w-1 -translate-y-1/2 rounded-full"
                      style={{
                        left: `${pctPosition(inputs.compPrice)}%`,
                        backgroundColor: "var(--text-muted)",
                      }}
                      title={`Competitor: $${inputs.compPrice.toFixed(2)}`}
                    />
                    {/* Recommended price marker */}
                    {recPrice !== null && (
                      <div
                        className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 transition-all duration-150"
                        style={{
                          left: `${pctPosition(recPrice)}%`,
                          backgroundColor: "var(--accent)",
                          borderColor: "var(--bg-surface)",
                        }}
                        title={`Recommended: $${recPrice.toFixed(2)}`}
                      />
                    )}
                  </div>
                  <div
                    className="mt-2 flex items-center gap-4 text-[11px]"
                    style={{ color: "var(--text-muted)" }}
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <span
                        className="inline-block h-2 w-2 rounded-full"
                        style={{ backgroundColor: "var(--accent)" }}
                      />
                      Policy price
                    </span>
                    <span className="inline-flex items-center gap-1.5">
                      <span
                        className="inline-block h-2 w-1 rounded-full"
                        style={{ backgroundColor: "var(--text-muted)" }}
                      />
                      Competitor
                    </span>
                  </div>
                </div>
              </>
            )}
          </div>

          {/* 2x2 Financial & Telemetry Grid */}
          <div
            className="mt-6 grid grid-cols-2 gap-3 border-t pt-5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div>
              <div
                className="text-xs"
                style={{ color: "var(--text-muted)" }}
              >
                Unit margin
              </div>
              <div className="font-mono-num mt-0.5 text-sm font-semibold">
                {result
                  ? `$${result.expected_margin_per_unit.toFixed(2)}`
                  : "—"}
                {grossMarginPct !== null && (
                  <span
                    className="ml-1.5 text-xs font-normal"
                    style={{ color: "var(--text-muted)" }}
                  >
                    ({grossMarginPct.toFixed(0)}%)
                  </span>
                )}
              </div>
            </div>

            <div>
              <div
                className="text-xs"
                style={{ color: "var(--text-muted)" }}
              >
                Inventory pacing
              </div>
              <div className="mt-0.5 text-sm font-semibold">{pacingLabel}</div>
            </div>

            <div>
              <div
                className="text-xs"
                style={{ color: "var(--text-muted)" }}
              >
                ONNX CPU latency
              </div>
              <div className="font-mono-num mt-0.5 text-sm font-semibold">
                {result ? `${result.inference_latency_ms.toFixed(3)} ms` : "—"}
              </div>
            </div>

            <div>
              <div
                className="text-xs"
                style={{ color: "var(--text-muted)" }}
              >
                API round-trip
              </div>
              <div className="font-mono-num mt-0.5 text-sm font-semibold">
                {roundTripMs !== null ? `${roundTripMs.toFixed(1)} ms` : "—"}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
