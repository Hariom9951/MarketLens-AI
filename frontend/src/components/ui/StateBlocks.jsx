import React from "react";
import { LuInbox, LuShieldAlert, LuTriangleAlert } from "react-icons/lu";

export function LoadingState({ label = "Loading market analytics..." }) {
  return (
    <div className="card" style={{ display: "flex", alignItems: "center", gap: 14, padding: 28 }}>
      <div className="spinner" aria-hidden="true" />
      <span className="muted">{label}</span>
    </div>
  );
}

export function ErrorState({ message, onRetry }) {
  return (
    <div className="card" role="alert" style={{ borderColor: "var(--danger)" }}>
      <div style={{ display: "flex", alignItems: "center", gap: 10, color: "var(--danger)", fontWeight: 600 }}>
        <LuTriangleAlert />
        <span>Unable to load data</span>
      </div>
      <p style={{ margin: "8px 0 14px", color: "var(--text-2)", fontSize: "0.92rem" }}>
        {message || "An unexpected error occurred while contacting the backend API."}
      </p>
      {onRetry && (
        <button type="button" className="btn" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title = "No data available", detail = "Select another instrument or timeframe." }) {
  return (
    <div className="card" style={{ textAlign: "center", padding: 36 }}>
      <LuInbox size={28} className="muted" />
      <h3 style={{ margin: "10px 0 6px" }}>{title}</h3>
      <p className="muted" style={{ margin: 0 }}>{detail}</p>
    </div>
  );
}

export function DisclaimerBanner({ text }) {
  return (
    <div className="disclaimer-box">
      <strong style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
        <LuShieldAlert /> Educational & Research Disclaimer:
      </strong>{" "}
      {text ||
        "MarketLens AI is strictly for educational research and portfolio demonstration. Outputs are historical/probabilistic and never constitute financial advice or return guarantees."}
    </div>
  );
}
