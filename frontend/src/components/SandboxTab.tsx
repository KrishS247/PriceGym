export function SandboxTab() {
  return (
    <section
      className="rounded-lg border p-6"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderColor: "var(--border-subtle)",
      }}
    >
      <h2 className="text-base font-semibold">Live Inference Sandbox</h2>
      <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
        Interactive ONNX pricing sliders and live latency telemetry — scheduled for Day 6.
      </p>
    </section>
  );
}
