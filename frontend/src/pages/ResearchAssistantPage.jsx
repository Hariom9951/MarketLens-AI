import React, { useEffect, useState } from "react";
import { LuBookOpen, LuSend } from "react-icons/lu";
import { askResearchAssistant, getStocks } from "../services/api";
import { DisclaimerBanner } from "../components/ui/StateBlocks";

const SAMPLE_QUESTIONS = [
  "How is RSI-14 interpreted and what are its limitations?",
  "Why does MarketLens AI prevent random train-test shuffling?",
  "What does Value at Risk (VaR 95%) measure?",
  "What are the key business drivers and risks for TCS?",
  "Summarize the current technicals, risk, and 5-day ML forecast for RELIANCE.",
];

export default function ResearchAssistantPage() {
  const [stocks, setStocks] = useState([]);
  const [symbol, setSymbol] = useState("TCS");
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    getStocks().then((r) => setStocks(r.stocks || [])).catch(() => {});
  }, []);

  const submitQuestion = async (qText) => {
    const q = (qText ?? question).trim();
    if (!q || busy) return;
    setQuestion("");
    setHistory((h) => [...h, { role: "user", text: q, symbol }]);
    setBusy(true);
    try {
      const res = await askResearchAssistant(q, symbol);
      setHistory((h) => [...h, { role: "assistant", payload: res }]);
    } catch (err) {
      setHistory((h) => [
        ...h,
        {
          role: "assistant",
          error: err.response?.data?.error || "Research assistant endpoint is unavailable right now.",
        },
      ]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>AI Financial Research Assistant</h1>
          <p>
            Document-grounded extractive QA powered by SQLite FTS5 + TF-IDF retrieval with exact source citations (zero
            paid LLM APIs).
          </p>
        </div>
        <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.86rem", fontWeight: 600 }}>
          <span className="muted">Context Asset</span>
          <select className="select" value={symbol} onChange={(e) => setSymbol(e.target.value)} aria-label="Context asset">
            <option value="">General Market Knowledge</option>
            {stocks.map((s) => (
              <option key={s.symbol} value={s.symbol}>{s.symbol} — {s.name}</option>
            ))}
          </select>
        </label>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 14 }}>
          {SAMPLE_QUESTIONS.map((q) => (
            <button
              key={q}
              type="button"
              className="btn"
              style={{ fontSize: "0.8rem", padding: "6px 10px" }}
              onClick={() => submitQuestion(q)}
              disabled={busy}
            >
              {q}
            </button>
          ))}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitQuestion();
          }}
          style={{ display: "flex", gap: 10 }}
        >
          <input
            type="text"
            className="input"
            style={{ flex: 1 }}
            placeholder="Ask about indicators, market terminology, ML validation, or a selected stock..."
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            aria-label="Research question"
          />
          <button type="submit" className="btn btn-primary" disabled={busy || !question.trim()}>
            <LuSend /> {busy ? "Retrieving..." : "Ask"}
          </button>
        </form>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        {history.length === 0 && (
          <div className="card muted" style={{ textAlign: "center", padding: 32 }}>
            Select a sample question above or ask your own question. Every answer cites retrieved documents and clearly
            labels extractive mode.
          </div>
        )}

        {history.map((item, idx) =>
          item.role === "user" ? (
            <div key={idx} className="card" style={{ background: "var(--surface-2)" }}>
              <div className="kpi-label">Question {item.symbol ? `· ${item.symbol}` : ""}</div>
              <div style={{ fontWeight: 600, marginTop: 4 }}>{item.text}</div>
            </div>
          ) : item.error ? (
            <div key={idx} className="card" style={{ borderColor: "var(--danger)", color: "var(--danger)" }}>
              {item.error}
            </div>
          ) : (
            <div key={idx} className="card">
              <div className="card-title" style={{ flexWrap: "wrap" }}>
                <span style={{ display: "inline-flex", gap: 8, alignItems: "center" }}>
                  <LuBookOpen /> Research Response
                </span>
                <div style={{ display: "flex", gap: 8 }}>
                  <span className="badge badge-info">{item.payload.answer_mode_label}</span>
                  {item.payload.insufficient_evidence && (
                    <span className="badge badge-warning">Insufficient Evidence</span>
                  )}
                </div>
              </div>

              <div style={{ whiteSpace: "pre-wrap", fontSize: "0.93rem", color: "var(--text-2)" }}>
                {item.payload.answer}
              </div>

              {(item.payload.sources || []).length > 0 && (
                <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid var(--border)" }}>
                  <div className="kpi-label" style={{ marginBottom: 8 }}>Retrieved Sources & Citations</div>
                  <div style={{ display: "grid", gap: 8 }}>
                    {item.payload.sources.map((src, sIdx) => (
                      <div key={sIdx} style={{ padding: 10, borderRadius: 8, background: "var(--surface-2)", fontSize: "0.84rem" }}>
                        <strong>[{src.id}] {src.title}</strong>{" "}
                        <span className="muted">({src.source}{src.relevance_score != null ? ` · score ${src.relevance_score}` : ""})</span>
                        {src.excerpt && <p style={{ margin: "6px 0 0", color: "var(--text-2)" }}>{src.excerpt}</p>}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )
        )}
      </div>

      <DisclaimerBanner />
    </div>
  );
}
