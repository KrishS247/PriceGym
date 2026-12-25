import type { EChartsOption } from "echarts";
import { Play } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ApiError,
  type SimulateRequest,
  type SimulateResponse,
  priceGymApi,
} from "../api/client";
import { EChart } from "./EChart";

interface SimulatorTabProps {
  darkMode: boolean;
}

const DEFAULT_FORM: SimulateRequest = {
  unit_cost: 25.0,
  ref_price: 60.0,
  min_price: 20.0,
  max_price: 100.0,
  initial_inventory: 500,
  episode_days: 90,
  base_demand: 6.5,
  elasticity: 1.85,
  seed: 42,
};

function formatCurrency(val: number): string {
  return `$${val.toLocaleString(undefined, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

export function SimulatorTab({ darkMode }: SimulatorTabProps) {
  const [form, setForm] = useState<SimulateRequest>(DEFAULT_FORM);
  const [sim, setSim] = useState<SimulateResponse | null>(null);
  const [execMs, setExecMs] = useState<number | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const runSimulation = useCallback(async (payload: SimulateRequest) => {
    setLoading(true);
    setError(null);
    try {
      const { data, roundTripMs } = await priceGymApi.simulate(payload);
      setSim(data);
      setExecMs(roundTripMs);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.detail : "Simulation request failed."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    runSimulation(DEFAULT_FORM);
  }, [runSimulation]);

  const handleField = (field: keyof SimulateRequest, raw: string) => {
    const parsed = Number(raw);
    if (!Number.isNaN(parsed)) {
      setForm((prev) => ({ ...prev, [field]: parsed }));
    }
  };

  const chartColors = useMemo(
    () => ({
      text: darkMode ? "#a8a69d" : "#595852",
      grid: darkMode ? "#262823" : "#eceae3",
      tooltipBg: darkMode ? "#181917" : "#ffffff",
      tooltipBorder: darkMode ? "#3e403a" : "#e4e2da",
      tooltipText: darkMode ? "#f2f1ec" : "#171715",
      ppo: darkMode ? "#22c55e" : "#166534",
      rule: darkMode ? "#f59e0b" : "#b45309",
      staticLine: darkMode ? "#8b8980" : "#78716c",
      comp: darkMode ? "#60a5fa" : "#2563eb",
    }),
    [darkMode]
  );

  const marginChartOption: EChartsOption = useMemo(() => {
    if (!sim) return {};
    return {
      animationDuration: 350,
      tooltip: {
        trigger: "axis",
        backgroundColor: chartColors.tooltipBg,
        borderColor: chartColors.tooltipBorder,
        textStyle: { color: chartColors.tooltipText, fontSize: 12 },
        valueFormatter: (v) =>
          typeof v === "number" ? `$${v.toLocaleString()}` : String(v),
      },
      legend: {
        top: 0,
        left: 0,
        textStyle: { color: chartColors.text, fontSize: 12 },
        itemWidth: 14,
        itemHeight: 8,
      },
      grid: { top: 38, left: 64, right: 20, bottom: 32 },
      xAxis: {
        type: "category",
        data: sim.days.map((d) => `D${d}`),
        axisLine: { lineStyle: { color: chartColors.grid } },
        axisLabel: { color: chartColors.text, fontSize: 11 },
      },
      yAxis: {
        type: "value",
        splitLine: { lineStyle: { color: chartColors.grid } },
        axisLabel: {
          color: chartColors.text,
          fontSize: 11,
          formatter: (val: number) => `$${(val / 1000).toFixed(0)}k`,
        },
      },
      series: [
        {
          name: "PPO Policy",
          type: "line",
          showSymbol: false,
          smooth: 0.15,
          lineStyle: { width: 2.5, color: chartColors.ppo },
          itemStyle: { color: chartColors.ppo },
          data: sim.ppo_cum_margin,
        },
        {
          name: "Rule-Based Markdown",
          type: "line",
          showSymbol: false,
          smooth: 0.15,
          lineStyle: { width: 2, color: chartColors.rule },
          itemStyle: { color: chartColors.rule },
          data: sim.rule_cum_margin,
        },
        {
          name: "Static Price",
          type: "line",
          showSymbol: false,
          lineStyle: { width: 1.8, type: "dashed", color: chartColors.staticLine },
          itemStyle: { color: chartColors.staticLine },
          data: sim.static_cum_margin,
        },
      ],
    };
  }, [sim, chartColors]);

  const trajectoryChartOption: EChartsOption = useMemo(() => {
    if (!sim) return {};
    return {
      animationDuration: 350,
      tooltip: {
        trigger: "axis",
        backgroundColor: chartColors.tooltipBg,
        borderColor: chartColors.tooltipBorder,
        textStyle: { color: chartColors.tooltipText, fontSize: 12 },
      },
      legend: {
        top: 0,
        left: 0,
        textStyle: { color: chartColors.text, fontSize: 12 },
        itemWidth: 14,
        itemHeight: 8,
      },
      grid: { top: 44, left: 54, right: 56, bottom: 32 },
      xAxis: {
        type: "category",
        data: sim.days.map((d) => `D${d}`),
        axisLine: { lineStyle: { color: chartColors.grid } },
        axisLabel: { color: chartColors.text, fontSize: 11 },
      },
      yAxis: [
        {
          type: "value",
          name: "Price ($)",
          nameTextStyle: { color: chartColors.text, fontSize: 11 },
          splitLine: { lineStyle: { color: chartColors.grid } },
          axisLabel: {
            color: chartColors.text,
            fontSize: 11,
            formatter: "${value}",
          },
        },
        {
          type: "value",
          name: "Inventory",
          nameTextStyle: { color: chartColors.text, fontSize: 11 },
          splitLine: { show: false },
          axisLabel: { color: chartColors.text, fontSize: 11 },
        },
      ],
      series: [
        {
          name: "PPO Price ($)",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { width: 2.4, color: chartColors.ppo },
          itemStyle: { color: chartColors.ppo },
          data: sim.ppo_price,
        },
        {
          name: "Rule Price ($)",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { width: 1.8, color: chartColors.rule },
          itemStyle: { color: chartColors.rule },
          data: sim.rule_price,
        },
        {
          name: "Competitor ($)",
          type: "line",
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { width: 1.4, type: "dotted", color: chartColors.comp },
          itemStyle: { color: chartColors.comp },
          data: sim.comp_price,
        },
        {
          name: "PPO Inventory",
          type: "line",
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { width: 1.5, type: "dashed", color: chartColors.ppo, opacity: 0.6 },
          areaStyle: { color: chartColors.ppo, opacity: 0.08 },
          itemStyle: { color: chartColors.ppo },
          data: sim.ppo_inventory,
        },
        {
          name: "Rule Inventory",
          type: "line",
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { width: 1.5, type: "dashed", color: chartColors.rule, opacity: 0.55 },
          itemStyle: { color: chartColors.rule },
          data: sim.rule_inventory,
        },
      ],
    };
  }, [sim, chartColors]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">
            Custom 90-Day Simulator
          </h1>
          <p className="mt-0.5 text-sm" style={{ color: "var(--text-secondary)" }}>
            Backtest the ONNX PPO policy against static and rule-based markdown
            baselines on custom SKU economics.
          </p>
        </div>
        {execMs !== null && (
          <span
            className="font-mono-num text-xs"
            style={{ color: "var(--text-muted)" }}
          >
            Simulated in {execMs.toFixed(0)} ms
          </span>
        )}
      </div>

      {/* Parameter Form */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          runSimulation(form);
        }}
        className="rounded-lg border p-5"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
          {(
            [
              ["unit_cost", "Unit cost ($)", 0.5],
              ["ref_price", "Reference price ($)", 1],
              ["min_price", "Min price ($)", 1],
              ["max_price", "Max price ($)", 1],
              ["initial_inventory", "Initial stock", 10],
              ["episode_days", "Season days", 1],
              ["base_demand", "Base daily demand", 0.5],
              ["elasticity", "Price elasticity", 0.05],
              ["seed", "Random seed", 1],
            ] as const
          ).map(([key, label, step]) => (
            <label key={key} className="block">
              <span
                className="mb-1 block text-xs font-medium"
                style={{ color: "var(--text-secondary)" }}
              >
                {label}
              </span>
              <input
                type="number"
                step={step}
                value={form[key]}
                onChange={(e) => handleField(key, e.target.value)}
                className="font-mono-num w-full rounded-md border px-2.5 py-1.5 text-sm outline-none transition-colors"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-primary)",
                }}
              />
            </label>
          ))}

          <div className="flex items-end">
            <button
              type="submit"
              disabled={loading}
              className="inline-flex w-full items-center justify-center gap-2 rounded-md px-3.5 py-2 text-sm font-medium text-white transition-opacity cursor-pointer disabled:opacity-60"
              style={{ backgroundColor: "var(--accent)" }}
            >
              <Play size={14} />
              {loading ? "Running…" : "Run Backtest"}
            </button>
          </div>
        </div>

        {error && (
          <div
            className="mt-4 rounded-md border px-3 py-2 text-sm"
            style={{
              backgroundColor: "var(--danger-soft)",
              borderColor: "var(--border-subtle)",
              color: "var(--danger)",
            }}
          >
            {error}
          </div>
        )}
      </form>

      {/* KPI Strip */}
      {sim && (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div
            className="rounded-lg border p-5"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>
              Margin lift vs. static baseline
            </div>
            <div
              className="font-mono-num mt-1.5 text-2xl font-semibold"
              style={{
                color:
                  sim.margin_lift_vs_static_pct >= 0
                    ? "var(--accent)"
                    : "var(--danger)",
              }}
            >
              {sim.margin_lift_vs_static_pct >= 0 ? "+" : ""}
              {sim.margin_lift_vs_static_pct.toFixed(2)}%
            </div>
            <div
              className="font-mono-num mt-1 text-xs"
              style={{ color: "var(--text-secondary)" }}
            >
              {formatCurrency(sim.ppo_total_margin)} vs{" "}
              {formatCurrency(sim.static_total_margin)}
            </div>
          </div>

          <div
            className="rounded-lg border p-5"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>
              Margin lift vs. rule-based heuristic
            </div>
            <div
              className="font-mono-num mt-1.5 text-2xl font-semibold"
              style={{
                color:
                  sim.margin_lift_vs_rule_pct >= 0
                    ? "var(--accent)"
                    : "var(--danger)",
              }}
            >
              {sim.margin_lift_vs_rule_pct >= 0 ? "+" : ""}
              {sim.margin_lift_vs_rule_pct.toFixed(2)}%
            </div>
            <div
              className="font-mono-num mt-1 text-xs"
              style={{ color: "var(--text-secondary)" }}
            >
              {formatCurrency(sim.ppo_total_margin)} vs{" "}
              {formatCurrency(sim.rule_total_margin)}
            </div>
          </div>

          <div
            className="rounded-lg border p-5"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="text-xs" style={{ color: "var(--text-muted)" }}>
              PPO sell-through rate
            </div>
            <div className="font-mono-num mt-1.5 text-2xl font-semibold">
              {sim.sell_through_pct.toFixed(1)}%
            </div>
            <div
              className="font-mono-num mt-1 text-xs"
              style={{ color: "var(--text-secondary)" }}
            >
              {sim.ppo_inventory[sim.ppo_inventory.length - 1]} units remaining
              at Day {sim.days.length}
            </div>
          </div>
        </div>
      )}

      {/* Charts */}
      {sim && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div
            className="rounded-lg border p-5"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <h2 className="mb-3 text-sm font-semibold">
              Cumulative Gross Margin
            </h2>
            <EChart option={marginChartOption} height={310} />
          </div>

          <div
            className="rounded-lg border p-5"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <h2 className="mb-3 text-sm font-semibold">
              Price Trajectory & Inventory Drawdown
            </h2>
            <EChart option={trajectoryChartOption} height={310} />
          </div>
        </div>
      )}
    </div>
  );
}
