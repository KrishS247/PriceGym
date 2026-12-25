export function ShopifyTab() {
  return (
    <section
      className="rounded-lg border p-6"
      style={{
        backgroundColor: "var(--bg-surface)",
        borderColor: "var(--border-subtle)",
      }}
    >
      <h2 className="text-base font-semibold">Shopify Store & Guardrails</h2>
      <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
        Connected catalog, Shadow Mode guardrails, flash-sale trigger, and audit ledger — scheduled for Day 8.
      </p>
    </section>
  );
}
