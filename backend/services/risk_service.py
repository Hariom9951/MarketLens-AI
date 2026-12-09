"""Risk calculation facade delegating to `analytics.risk`."""

from analytics.risk import calculate_risk

__all__ = ["calculate_risk"]
