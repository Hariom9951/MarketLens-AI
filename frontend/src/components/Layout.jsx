import React, { useEffect, useState } from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { LuActivity, LuMenu, LuMoon, LuSun, LuX } from "react-icons/lu";
import { useTheme } from "./ThemeContext";
import styles from "./Layout.module.css";

const NAV_ITEMS = [
  { to: "/", label: "Overview", end: true },
  { to: "/explorer", label: "Market Explorer" },
  { to: "/forecasting", label: "Forecasting" },
  { to: "/models", label: "Model Comparison" },
  { to: "/explainability", label: "Explainable AI" },
  { to: "/sentiment", label: "Sentiment" },
  { to: "/assistant", label: "Research Assistant" },
  { to: "/methodology", label: "Data & Methodology" },
  { to: "/about", label: "About & Limits" },
];

export default function Layout({ children }) {
  const { theme, toggleTheme } = useTheme();
  const [menuOpen, setMenuOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    setMenuOpen(false);
  }, [location.pathname]);

  const linkClass = ({ isActive }) => `${styles.navLink} ${isActive ? styles.navActive : ""}`;

  return (
    <div className="app-shell">
      <header className={styles.topbar}>
        <div className={styles.topbarInner}>
          <Link to="/" className={styles.brand} aria-label="MarketLens AI home">
            <span className={styles.logoMark} aria-hidden="true">
              <LuActivity />
            </span>
            <span>
              MarketLens <span className={styles.brandSub}>AI</span>
            </span>
          </Link>

          <nav className={styles.nav} aria-label="Primary navigation">
            {NAV_ITEMS.map((item) => (
              <NavLink key={item.to} to={item.to} end={item.end} className={linkClass}>
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className={styles.actions}>
            <button
              type="button"
              className="btn"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              title="Toggle theme"
              style={{ padding: "7px 10px" }}
            >
              {theme === "dark" ? <LuSun /> : <LuMoon />}
            </button>
            <button
              type="button"
              className={`btn ${styles.mobileBtn}`}
              onClick={() => setMenuOpen((v) => !v)}
              aria-label={menuOpen ? "Close menu" : "Open menu"}
              aria-expanded={menuOpen}
              style={{ padding: "7px 10px" }}
            >
              {menuOpen ? <LuX /> : <LuMenu />}
            </button>
          </div>
        </div>

        {menuOpen && (
          <nav className={styles.mobileNav} aria-label="Mobile navigation">
            {NAV_ITEMS.map((item) => (
              <NavLink key={item.to} to={item.to} end={item.end} className={linkClass}>
                {item.label}
              </NavLink>
            ))}
          </nav>
        )}
      </header>

      <main className="page-wrap">{children}</main>

      <footer className={styles.footer}>
        <div className={styles.footerInner}>
          <span>
            <strong>MarketLens AI</strong> — Developed & extended by Hariom (upstream MIT attribution:{" "}
            <a href="https://github.com/SrigadaAkshayKumar/stock" target="_blank" rel="noopener noreferrer">
              SrigadaAkshayKumar/stock
            </a>
            )
          </span>
          <span>Educational & research platform only · Zero paid APIs · Free-tier 512 MB RAM optimized</span>
        </div>
      </footer>
    </div>
  );
}
