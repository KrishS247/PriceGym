import { RefreshCw, ShieldCheck, Zap } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import {
  ApiError,
  type FlashSaleResponse,
  type GuardrailConfig,
  type RepricingAuditRecord,
  type ShopifyProduct,
  priceGymApi,
} from "../api/client";

export function ShopifyTab() {
  const [mode, setMode] = useState<"live" | "demo">("demo");
  const [storeDomain, setStoreDomain] = useState<string | null>(null);
  const [products, setProducts] = useState<ShopifyProduct[]>([]);
  const [selectedSku, setSelectedSku] = useState<string | null>(null);

  const [config, setConfig] = useState<GuardrailConfig>({
    shadow_mode: true,
    min_margin_pct: 0.15,
    max_daily_change_pct: 0.15,
  });
  const [history, setHistory] = useState<RepricingAuditRecord[]>([]);
  const [lastFlashSale, setLastFlashSale] = useState<FlashSaleResponse | null>(
    null
  );

  const [loading, setLoading] = useState<boolean>(true);
  const [savingConfig, setSavingConfig] = useState<boolean>(false);
  const [configSavedNote, setConfigSavedNote] = useState<boolean>(false);
  const [runningFlashSale, setRunningFlashSale] = useState<boolean>(false);
  const [cooldownSec, setCooldownSec] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [prodRes, cfgRes, histRes] = await Promise.all([
        priceGymApi.getShopifyProducts(),
        priceGymApi.getShopifyConfig(),
        priceGymApi.getShopifyHistory(),
      ]);
      setMode(prodRes.data.mode);
      setStoreDomain(prodRes.data.store_domain);
      setProducts(prodRes.data.products);
      setSelectedSku((prev) => prev ?? prodRes.data.products[0]?.sku ?? null);
      setConfig(cfgRes.data);
      setHistory(histRes.data);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : "Failed to load Shopify store state."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  useEffect(() => {
    if (cooldownSec <= 0) return;
    const id = window.setInterval(() => {
      setCooldownSec((s) => (s > 1 ? s - 1 : 0));
    }, 1000);
    return () => window.clearInterval(id);
  }, [cooldownSec]);

  const handleSaveConfig = async () => {
    setSavingConfig(true);
    setError(null);
    try {
      const { data } = await priceGymApi.updateShopifyConfig(config);
      setConfig(data);
      setConfigSavedNote(true);
      window.setTimeout(() => setConfigSavedNote(false), 2000);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail : "Failed to save guardrails."
      );
    } finally {
      setSavingConfig(false);
    }
  };

  const handleFlashSale = async () => {
    setRunningFlashSale(true);
    setError(null);
    try {
      const { data } = await priceGymApi.simulateFlashSale({
        sku: selectedSku ?? undefined,
        units_decrement: 15,
      });
      setLastFlashSale(data);
      setCooldownSec(data.cooldown_seconds);
      await loadAll();
    } catch (err) {
      if (err instanceof ApiError && err.status === 429) {
        const match = err.detail.match(/([\d.]+)s/);
        setCooldownSec(match ? Math.ceil(Number(match[1])) : 30);
        setError(err.detail);
      } else {
        setError(
          err instanceof ApiError ? err.detail : "Flash-sale simulation failed."
        );
      }
    } finally {
      setRunningFlashSale(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-lg font-semibold tracking-tight">
              Shopify Store & Guardrails
            </h1>
            <span
              className="font-mono-num rounded border px-2 py-0.5 text-[11px]"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor:
                  mode === "live" ? "var(--accent-soft)" : "var(--bg-subtle)",
                color:
                  mode === "live" ? "var(--accent)" : "var(--text-secondary)",
              }}
            >
              {mode === "live" ? `live · ${storeDomain}` : "demo · mock catalog"}
            </span>
          </div>
          <p className="mt-0.5 text-sm" style={{ color: "var(--text-secondary)" }}>
            Configure production safety circuit breakers, trigger a simulated
            demand shock, and inspect the repricing audit ledger.
          </p>
        </div>

        <button
          type="button"
          onClick={loadAll}
          disabled={loading}
          className="inline-flex items-center gap-1.5 self-start rounded-md border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer sm:self-auto"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
            color: "var(--text-secondary)",
          }}
        >
          <RefreshCw size={13} className={loading ? "animate-spin" : ""} />
          Refresh
        </button>
      </div>

      {error && (
        <div
          className="rounded-lg border px-4 py-3 text-sm"
          style={{
            backgroundColor: "var(--warn-soft)",
            borderColor: "var(--border-subtle)",
            color: "var(--warn)",
          }}
        >
          {error}
        </div>
      )}

      {/* Top 12-col Grid: Catalog (7) + Guardrails & Flash Sale (5) */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Catalog Table */}
        <div
          className="rounded-lg border lg:col-span-7 overflow-hidden"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div
            className="flex items-center justify-between border-b px-5 py-3.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <h2 className="text-sm font-semibold">Connected Catalog</h2>
            <span className="text-xs" style={{ color: "var(--text-muted)" }}>
              Select a SKU to target with flash sale
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm border-collapse">
              <thead>
                <tr
                  className="border-b text-xs"
                  style={{
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-muted)",
                  }}
                >
                  <th className="px-5 py-2.5 font-medium">SKU / Product</th>
                  <th className="px-3 py-2.5 font-medium text-right">Price</th>
                  <th className="px-3 py-2.5 font-medium text-right">Cost</th>
                  <th className="px-3 py-2.5 font-medium text-right">Margin</th>
                  <th className="px-5 py-2.5 font-medium text-right">Stock</th>
                </tr>
              </thead>
              <tbody>
                {products.map((p) => {
                  const isSelected = p.sku === selectedSku;
                  const unitMargin = p.current_price - p.unit_cost;
                  return (
                    <tr
                      key={p.variant_id}
                      onClick={() => setSelectedSku(p.sku)}
                      className="border-b last:border-b-0 cursor-pointer transition-colors"
                      style={{
                        borderColor: "var(--border-subtle)",
                        backgroundColor: isSelected
                          ? "var(--bg-subtle)"
                          : "transparent",
                      }}
                    >
                      <td className="px-5 py-3">
                        <div className="font-medium">{p.title}</div>
                        <div
                          className="font-mono-num text-xs"
                          style={{ color: "var(--text-muted)" }}
                        >
                          {p.sku}
                        </div>
                      </td>
                      <td className="font-mono-num px-3 py-3 text-right font-semibold">
                        ${p.current_price.toFixed(2)}
                      </td>
                      <td
                        className="font-mono-num px-3 py-3 text-right"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        ${p.unit_cost.toFixed(2)}
                      </td>
                      <td
                        className="font-mono-num px-3 py-3 text-right"
                        style={{ color: "var(--accent)" }}
                      >
                        ${unitMargin.toFixed(2)}
                      </td>
                      <td className="font-mono-num px-5 py-3 text-right">
                        {p.inventory_quantity}
                      </td>
                    </tr>
                  );
                })}
                {!loading && products.length === 0 && (
                  <tr>
                    <td
                      colSpan={5}
                      className="px-5 py-6 text-center text-sm"
                      style={{ color: "var(--text-muted)" }}
                    >
                      No products found.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Guardrails & Flash-Sale Control Card */}
        <div
          className="flex flex-col justify-between rounded-lg border p-5 lg:col-span-5 space-y-5"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
          }}
        >
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="inline-flex items-center gap-2 text-sm font-semibold">
                <ShieldCheck size={15} />
                Safety Guardrails
              </h2>
              {configSavedNote && (
                <span
                  className="text-xs font-medium"
                  style={{ color: "var(--accent)" }}
                >
                  Saved
                </span>
              )}
            </div>

            {/* Shadow mode switch */}
            <div
              className="flex items-center justify-between rounded-md border p-3"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-canvas)",
              }}
            >
              <div className="pr-3">
                <div className="text-sm font-medium">Shadow mode</div>
                <div className="text-xs" style={{ color: "var(--text-muted)" }}>
                  {config.shadow_mode
                    ? "Logs recommendations without mutating Shopify prices."
                    : "Live updates enabled — prices mutate on Shopify."}
                </div>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={config.shadow_mode}
                onClick={() =>
                  setConfig((c) => ({ ...c, shadow_mode: !c.shadow_mode }))
                }
                className="relative h-6 w-11 shrink-0 rounded-full transition-colors cursor-pointer"
                style={{
                  backgroundColor: config.shadow_mode
                    ? "var(--warn)"
                    : "var(--accent)",
                }}
              >
                <span
                  className="block h-5 w-5 rounded-full bg-white shadow transition-transform"
                  style={{
                    transform: config.shadow_mode
                      ? "translateX(22px)"
                      : "translateX(2px)",
                  }}
                />
              </button>
            </div>

            {/* Min margin floor */}
            <div>
              <div className="mb-1.5 flex justify-between text-xs">
                <span style={{ color: "var(--text-secondary)" }}>
                  Minimum margin floor
                </span>
                <span className="font-mono-num font-semibold">
                  {Math.round(config.min_margin_pct * 100)}% above cost
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={0.6}
                step={0.01}
                value={config.min_margin_pct}
                onChange={(e) =>
                  setConfig((c) => ({
                    ...c,
                    min_margin_pct: Number(e.target.value),
                  }))
                }
              />
            </div>

            {/* Max daily swing */}
            <div>
              <div className="mb-1.5 flex justify-between text-xs">
                <span style={{ color: "var(--text-secondary)" }}>
                  Max daily price swing
                </span>
                <span className="font-mono-num font-semibold">
                  ±{Math.round(config.max_daily_change_pct * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.4}
                step={0.01}
                value={config.max_daily_change_pct}
                onChange={(e) =>
                  setConfig((c) => ({
                    ...c,
                    max_daily_change_pct: Number(e.target.value),
                  }))
                }
              />
            </div>

            <button
              type="button"
              onClick={handleSaveConfig}
              disabled={savingConfig}
              className="w-full rounded-md border px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer"
              style={{
                borderColor: "var(--border-strong)",
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-primary)",
              }}
            >
              {savingConfig ? "Saving…" : "Save guardrail settings"}
            </button>
          </div>

          {/* Flash Sale Action */}
          <div
            className="border-t pt-4 space-y-3"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <button
              type="button"
              onClick={handleFlashSale}
              disabled={runningFlashSale || cooldownSec > 0}
              className="inline-flex w-full items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm font-medium text-white transition-opacity cursor-pointer disabled:opacity-50"
              style={{ backgroundColor: "var(--accent)" }}
            >
              <Zap size={14} />
              {cooldownSec > 0
                ? `Cooldown (${cooldownSec}s)`
                : runningFlashSale
                  ? "Running repricer…"
                  : `Simulate flash sale (-15 units · ${selectedSku ?? "SKU"})`}
            </button>

            {lastFlashSale && (
              <div
                className="rounded-md border p-3 text-xs space-y-1"
                style={{
                  borderColor: "var(--border-subtle)",
                  backgroundColor: "var(--bg-canvas)",
                }}
              >
                <div className="flex items-center justify-between font-medium">
                  <span className="font-mono-num">
                    {lastFlashSale.before.sku}
                  </span>
                  <span
                    className="font-mono-num"
                    style={{
                      color:
                        lastFlashSale.audit_record.status === "APPLIED"
                          ? "var(--accent)"
                          : "var(--warn)",
                    }}
                  >
                    {lastFlashSale.audit_record.status}
                  </span>
                </div>
                <div
                  className="font-mono-num"
                  style={{ color: "var(--text-secondary)" }}
                >
                  Stock: {lastFlashSale.before.inventory_quantity} →{" "}
                  {lastFlashSale.after.inventory_quantity} · Price: $
                  {lastFlashSale.before.current_price.toFixed(2)} → $
                  {lastFlashSale.audit_record.final_price.toFixed(2)}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Audit History Ledger */}
      <div
        className="rounded-lg border overflow-hidden"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div
          className="flex items-center justify-between border-b px-5 py-3.5"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <h2 className="text-sm font-semibold">Repricing Audit Ledger</h2>
          <span
            className="font-mono-num text-xs"
            style={{ color: "var(--text-muted)" }}
          >
            {history.length} recent records
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr
                className="border-b"
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-muted)",
                }}
              >
                <th className="px-5 py-2.5 font-medium">Timestamp (UTC)</th>
                <th className="px-3 py-2.5 font-medium">SKU</th>
                <th className="px-3 py-2.5 font-medium text-right">Old</th>
                <th className="px-3 py-2.5 font-medium text-right">AI Raw</th>
                <th className="px-3 py-2.5 font-medium text-right">Final</th>
                <th className="px-3 py-2.5 font-medium text-right">Stock</th>
                <th className="px-3 py-2.5 font-medium">Status</th>
                <th className="px-5 py-2.5 font-medium">Guardrail Notes</th>
              </tr>
            </thead>
            <tbody>
              {history.map((rec, idx) => (
                <tr
                  key={`${rec.timestamp}-${rec.sku}-${idx}`}
                  className="border-b last:border-b-0"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <td
                    className="font-mono-num px-5 py-2.5 whitespace-nowrap"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {rec.timestamp.replace("T", " ").slice(0, 19)}
                  </td>
                  <td className="font-mono-num px-3 py-2.5 font-medium whitespace-nowrap">
                    {rec.sku}
                  </td>
                  <td className="font-mono-num px-3 py-2.5 text-right">
                    ${rec.old_price.toFixed(2)}
                  </td>
                  <td
                    className="font-mono-num px-3 py-2.5 text-right"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    ${rec.raw_recommended_price.toFixed(2)}
                  </td>
                  <td className="font-mono-num px-3 py-2.5 text-right font-semibold">
                    ${rec.final_price.toFixed(2)}
                  </td>
                  <td
                    className="font-mono-num px-3 py-2.5 text-right whitespace-nowrap"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    {rec.inventory_before} → {rec.inventory_after}
                  </td>
                  <td className="px-3 py-2.5 whitespace-nowrap">
                    <span
                      className="font-mono-num rounded px-1.5 py-0.5 text-[11px]"
                      style={{
                        backgroundColor:
                          rec.status === "APPLIED"
                            ? "var(--accent-soft)"
                            : "var(--warn-soft)",
                        color:
                          rec.status === "APPLIED"
                            ? "var(--accent)"
                            : "var(--warn)",
                      }}
                    >
                      {rec.status}
                    </span>
                  </td>
                  <td
                    className="px-5 py-2.5 max-w-xs truncate"
                    style={{ color: "var(--text-secondary)" }}
                    title={rec.guardrail_notes.join(" | ")}
                  >
                    {rec.guardrail_notes.length > 0
                      ? rec.guardrail_notes.join(" · ")
                      : "Within bounds"}
                  </td>
                </tr>
              ))}
              {history.length === 0 && (
                <tr>
                  <td
                    colSpan={8}
                    className="px-5 py-8 text-center text-sm"
                    style={{ color: "var(--text-muted)" }}
                  >
                    No repricing events logged yet. Trigger a simulated flash
                    sale above to record an audit entry.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
