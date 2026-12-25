import { Moon, Sun } from "lucide-react";
import { useEffect, useState } from "react";
import { API_BASE_URL, type HealthResponse, priceGymApi } from "./api/client";
import { SandboxTab } from "./components/SandboxTab";
import { ShopifyTab } from "./components/ShopifyTab";
import { SimulatorTab } from "./components/SimulatorTab";

type TabId = "sandbox" | "simulator" | "shopify";

const TABS: { id: TabId; label: string }[] = [
  { id: "sandbox", label: "Inference Sandbox" },
  { id: "simulator", label: "90-Day Simulator" },
  { id: "shopify", label: "Shopify Store" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("sandbox");
  const [darkMode, setDarkMode] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [apiOffline, setApiOffline] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  useEffect(() => {
    let mounted = true;
    priceGymApi
      .getHealth()
      .then(({ data }) => {
        if (mounted) {
          setHealth(data);
          setApiOffline(false);
        }
      })
      .catch(() => {
        if (mounted) {
          setApiOffline(true);
        }
      });
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Quiet top bar */}
      <header
        className="border-b"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <div className="mx-auto max-w-6xl px-6">
          <div className="flex h-14 items-center justify-between gap-4">
            <div className="flex items-center gap-6">
              <div className="flex items-baseline gap-2.5">
                <span className="text-sm font-semibold tracking-tight">
                  PriceGym
                </span>
                <span
                  className="text-xs hidden sm:inline"
                  style={{ color: "var(--text-muted)" }}
                >
                  Dynamic Pricing Desk
                </span>
              </div>

              <nav className="flex items-center gap-1" aria-label="Workspace views">
                {TABS.map((tab) => {
                  const isActive = activeTab === tab.id;
                  return (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setActiveTab(tab.id)}
                      className="relative px-3 py-1.5 text-sm transition-colors cursor-pointer rounded-md"
                      style={{
                        color: isActive
                          ? "var(--text-primary)"
                          : "var(--text-secondary)",
                        fontWeight: isActive ? 600 : 400,
                        backgroundColor: isActive
                          ? "var(--bg-subtle)"
                          : "transparent",
                      }}
                    >
                      {tab.label}
                    </button>
                  );
                })}
              </nav>
            </div>

            <div className="flex items-center gap-3">
              {/* Subtle, functional API & model status */}
              <div
                className="hidden md:flex items-center gap-2 rounded-md border px-2.5 py-1 text-xs"
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                }}
                title={`API: ${API_BASE_URL}`}
              >
                <span
                  className="inline-block h-1.5 w-1.5 rounded-full"
                  style={{
                    backgroundColor: apiOffline
                      ? "var(--danger)"
                      : health?.model_loaded
                        ? "var(--accent)"
                        : "var(--warn)",
                  }}
                />
                <span className="font-mono-num">
                  {apiOffline
                    ? "api offline"
                    : health
                      ? `onnx · ${health.model_version}`
                      : "connecting…"}
                </span>
              </div>

              <button
                type="button"
                onClick={() => setDarkMode((prev) => !prev)}
                className="flex h-8 w-8 items-center justify-center rounded-md border transition-colors cursor-pointer"
                style={{
                  borderColor: "var(--border-subtle)",
                  color: "var(--text-secondary)",
                  backgroundColor: "var(--bg-surface)",
                }}
                aria-label="Toggle color theme"
                title={darkMode ? "Switch to light mode" : "Switch to dark mode"}
              >
                {darkMode ? <Sun size={15} /> : <Moon size={15} />}
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Main content area */}
      <main className="mx-auto w-full max-w-6xl flex-1 px-6 py-8">
        {apiOffline && (
          <div
            className="mb-6 rounded-lg border px-4 py-3 text-sm"
            style={{
              backgroundColor: "var(--warn-soft)",
              borderColor: "var(--border-subtle)",
              color: "var(--warn)",
            }}
          >
            Backend API unreachable at{" "}
            <span className="font-mono-num font-medium">{API_BASE_URL}</span>.
            Start it locally with{" "}
            <code className="font-mono-num">
              python -m uvicorn price_gym.api.app:app --reload --port 8000
            </code>
            .
          </div>
        )}

        {activeTab === "sandbox" && <SandboxTab />}
        {activeTab === "simulator" && <SimulatorTab darkMode={darkMode} />}
        {activeTab === "shopify" && <ShopifyTab />}
      </main>
    </div>
  );
}
