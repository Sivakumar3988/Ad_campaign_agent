"""Core advertising metrics. Safe against divide-by-zero."""
import numpy as np
import pandas as pd


def _div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.where(b > 0, a / np.where(b > 0, b, 1), 0.0)


def add_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ctr"] = _div(out["clicks"], out["impressions"])    # clicks / impressions
    out["cvr"] = _div(out["conversions"], out["clicks"])    # conversions / clicks
    out["cpa"] = _div(out["spend"], out["conversions"])     # cost per acquisition
    out["roas"] = _div(out["revenue"], out["spend"])        # return on ad spend
    return out
