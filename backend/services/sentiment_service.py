"""Sentiment service delegating to `analytics.sentiment`."""

from __future__ import annotations

from analytics.sentiment import FinancialSentimentAnalyzer, sentiment_analyzer


class EnhancedSentimentAnalyzer(FinancialSentimentAnalyzer):
    """Backward-compatible alias for `FinancialSentimentAnalyzer`."""

    def analyze_text_sentiment(self, text: str):
        return self.analyze_text(text)

    def analyze_news_articles(self, articles):
        return self.analyze_documents(articles)

    def _get_empty_sentiment_summary(self):
        return self.empty_summary()


def fetch_stock_news_with_sentiment(ticker: str):
    return sentiment_analyzer.get_symbol_sentiment(ticker)


enhanced_sentiment_analyzer = EnhancedSentimentAnalyzer()
