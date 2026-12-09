import axios from "axios";

// Same-origin by default when served by Flask; override with REACT_APP_API_URL in local dev.
export const API_BASE = (process.env.REACT_APP_API_URL || "").replace(/\/$/, "");
const PUBLIC_BASE = process.env.PUBLIC_URL || "";

const http = axios.create({
  baseURL: API_BASE,
  timeout: 15000,
});

async function fetchStaticSnapshot(symbol) {
  const clean = (symbol || "").toUpperCase().split(".")[0];
  try {
    const res = await fetch(`${PUBLIC_BASE}/snapshots/${clean}.json`);
    if (!res.ok) return null;
    const ct = res.headers.get("content-type") || "";
    if (!ct.includes("json")) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function fetchStaticPrecomputed() {
  try {
    const res = await fetch(`${PUBLIC_BASE}/static_demo.json`);
    if (!res.ok) return null;
    const ct = res.headers.get("content-type") || "";
    if (!ct.includes("json")) return null;
    return await res.json();
  } catch {
    return null;
  }
}

export async function getHealth() {
  const { data } = await http.get("/health");
  return data;
}

export async function getStocks() {
  try {
    const { data } = await http.get("/api/stocks");
    return { ...data, isStaticFallback: false };
  } catch (err) {
    const staticDemo = await fetchStaticPrecomputed();
    if (staticDemo?.stocks) {
      return { stocks: staticDemo.stocks, isStaticFallback: true };
    }
    throw err;
  }
}

export async function getDataStatus() {
  try {
    const { data } = await http.get("/api/data-status");
    return { ...data, isStaticFallback: false };
  } catch (err) {
    const staticDemo = await fetchStaticPrecomputed();
    if (staticDemo?.data_status) {
      return { ...staticDemo.data_status, isStaticFallback: true };
    }
    throw err;
  }
}

export async function getHistory(symbol, period = "1y") {
  try {
    const { data } = await http.get("/api/history", { params: { symbol, period } });
    return { ...data, isStaticFallback: false };
  } catch (err) {
    const snap = await fetchStaticSnapshot(symbol);
    if (snap?.prices) {
      return {
        symbol: snap.symbol,
        name: snap.company?.name || snap.symbol,
        currency: "INR",
        period,
        source: `static_snapshot (${snap.prices.source})`,
        dates: snap.prices.date,
        open: snap.prices.open,
        high: snap.prices.high,
        low: snap.prices.low,
        close: snap.prices.close,
        volume: snap.prices.volume,
        isStaticFallback: true,
      };
    }
    throw err;
  }
}

export async function getIndicators(symbol) {
  const { data } = await http.get(`/api/stock/${encodeURIComponent(symbol)}/indicators`);
  return data;
}

export async function getRisk(symbol) {
  const { data } = await http.get(`/api/stock/${encodeURIComponent(symbol)}/risk`);
  return data;
}

export async function getForecast(symbol, horizon = 5) {
  try {
    const { data } = await http.get("/api/forecast", { params: { symbol, horizon } });
    return { ...data, isStaticFallback: false };
  } catch (err) {
    const staticDemo = await fetchStaticPrecomputed();
    const fallback = staticDemo?.forecasts?.[symbol]?.[String(horizon)];
    if (fallback) return { ...fallback, isStaticFallback: true };
    throw err;
  }
}

export async function getModelInfo() {
  try {
    const { data } = await http.get("/api/model-info");
    return data;
  } catch (err) {
    const staticDemo = await fetchStaticPrecomputed();
    if (staticDemo?.model_info) return staticDemo.model_info;
    throw err;
  }
}

export async function getModelComparison(symbol = "", horizon = 5) {
  try {
    const params = symbol ? { symbol, horizon } : { horizon };
    const { data } = await http.get("/api/model-comparison", { params });
    return { ...data, isStaticFallback: false };
  } catch (err) {
    const staticDemo = await fetchStaticPrecomputed();
    if (staticDemo?.model_comparison?.[String(horizon)] && !symbol) {
      return { ...staticDemo.model_comparison[String(horizon)], isStaticFallback: true };
    }
    throw err;
  }
}

export async function getExplainability(symbol, horizon = 5) {
  try {
    const { data } = await http.get("/api/explainability", { params: { symbol, horizon } });
    return { ...data, isStaticFallback: false };
  } catch (err) {
    const staticDemo = await fetchStaticPrecomputed();
    const fb = staticDemo?.explainability?.[symbol]?.[String(horizon)];
    if (fb) return { ...fb, isStaticFallback: true };
    throw err;
  }
}

export async function getSymbolSentiment(symbol) {
  const { data } = await http.get("/api/sentiment", { params: { symbol } });
  return data;
}

export async function analyzeCustomSentiment(text) {
  const { data } = await http.post("/api/sentiment", { text });
  return data;
}

export async function askResearchAssistant(question, symbol = "") {
  const payload = symbol ? { question, symbol } : { question };
  const { data } = await http.post("/api/research", payload);
  return data;
}

export function reportDownloadUrl(symbol) {
  return `${API_BASE}/api/stock/${encodeURIComponent(symbol)}/report.pdf`;
}
