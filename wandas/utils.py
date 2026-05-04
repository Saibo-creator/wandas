"""
utils.py — lightweight data helpers for history DataFrames.
"""

from __future__ import annotations

import pandas as pd


def smooth(
    df: pd.DataFrame,
    col: str,
    window: int = 10,
    min_periods: int = 1,
) -> pd.Series:
    """
    Rolling mean of a column, grouped by run if 'run_name' is present.

    Returns a Series aligned to df.index, ready to add back or plot directly.

    Examples
    --------
    df["lr_smooth"] = smooth(df, "lr", window=20)
    """
    if "run_name" in df.columns:
        return (
            df.groupby("run_name")[col]
            .transform(lambda s: s.rolling(window, min_periods=min_periods).mean())
        )
    return df[col].rolling(window, min_periods=min_periods).mean()
