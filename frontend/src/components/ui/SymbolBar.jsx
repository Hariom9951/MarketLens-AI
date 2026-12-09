import React from "react";

export default function SymbolBar({
  stocks = [],
  symbol,
  onSymbolChange,
  horizon,
  onHorizonChange,
  period,
  onPeriodChange,
  periods = ["1mo", "3mo", "6mo", "1y", "2y", "5y", "max"],
}) {
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "center" }}>
      <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.85rem", fontWeight: 600 }}>
        <span className="muted">Asset</span>
        <select
          className="select"
          value={symbol}
          onChange={(e) => onSymbolChange(e.target.value)}
          aria-label="Select financial instrument"
        >
          {stocks.map((s) => (
            <option key={s.symbol} value={s.symbol}>
              {s.symbol} — {s.name} ({s.exchange})
            </option>
          ))}
        </select>
      </label>

      {onHorizonChange && (
        <div style={{ display: "flex", gap: 6 }} role="group" aria-label="Forecast horizon">
          {[1, 5].map((h) => (
            <button
              key={h}
              type="button"
              className={`btn ${horizon === h ? "btn-primary" : ""}`}
              onClick={() => onHorizonChange(h)}
            >
              {h}-Day Horizon
            </button>
          ))}
        </div>
      )}

      {onPeriodChange && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }} role="group" aria-label="History period">
          {periods.map((p) => (
            <button
              key={p}
              type="button"
              className={`btn ${period === p ? "btn-primary" : ""}`}
              style={{ padding: "6px 10px", fontSize: "0.8rem" }}
              onClick={() => onPeriodChange(p)}
            >
              {p.toUpperCase()}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
