import React, { Suspense, lazy, useEffect } from "react";
import { BrowserRouter as Router, Route, Routes } from "react-router-dom";
import "./styles/global.css";
import Layout from "./components/Layout";
import ErrorBoundary from "./components/ErrorBoundary";
import { ThemeProvider, useTheme } from "./components/ThemeContext";
import OverviewPage from "./pages/OverviewPage";
import ForecastingPage from "./pages/ForecastingPage";
import ModelComparisonPage from "./pages/ModelComparisonPage";
import ResearchAssistantPage from "./pages/ResearchAssistantPage";
import MethodologyPage from "./pages/MethodologyPage";
import AboutPage from "./pages/AboutPage";
import { LoadingState } from "./components/ui/StateBlocks";

const ExplorerPage = lazy(() => import("./pages/ExplorerPage"));
const ExplainabilityPage = lazy(() => import("./pages/ExplainabilityPage"));
const SentimentPage = lazy(() => import("./pages/SentimentPage"));

function ThemeBodySync() {
  const { theme } = useTheme();
  useEffect(() => {
    document.body.className = `theme-${theme}`;
  }, [theme]);
  return null;
}

export default function App() {
  return (
    <ErrorBoundary>
      <ThemeProvider>
        <ThemeBodySync />
        <Router basename={process.env.PUBLIC_URL || "/"}>
          <Layout>
            <Suspense fallback={<LoadingState label="Loading analytics workspace..." />}>
              <Routes>
                <Route path="/" element={<OverviewPage />} />
                <Route path="/explorer" element={<ExplorerPage />} />
                <Route path="/stock/:ticker" element={<ExplorerPage />} />
                <Route path="/forecasting" element={<ForecastingPage />} />
                <Route path="/models" element={<ModelComparisonPage />} />
                <Route path="/explainability" element={<ExplainabilityPage />} />
                <Route path="/sentiment" element={<SentimentPage />} />
                <Route path="/assistant" element={<ResearchAssistantPage />} />
                <Route path="/methodology" element={<MethodologyPage />} />
                <Route path="/about" element={<AboutPage />} />
              </Routes>
            </Suspense>
          </Layout>
        </Router>
      </ThemeProvider>
    </ErrorBoundary>
  );
}
