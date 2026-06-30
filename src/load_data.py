"""Typed loading of the dataset; the config dtype map keeps 1.5M rows in ~0.8 GB."""
from __future__ import annotations

import pandas as pd

from src.config import CFG, DATE_COL, DTYPES, RAW_CSV


def load_raw(nrows: int | None = "config", usecols: list[str] | None = None) -> pd.DataFrame:
    """Load the raw dataset with the project dtype map and parsed dates.

    nrows="config" (default) uses CFG.nrows (None = full file); pass an int to
    override or None to force the full file. usecols optionally restricts columns.
    """
    if nrows == "config":
        nrows = CFG.nrows

    if usecols is not None:
        dtypes = {c: t for c, t in DTYPES.items() if c in usecols}
        parse_dates = [DATE_COL] if DATE_COL in usecols else None
    else:
        dtypes = DTYPES
        parse_dates = [DATE_COL]

    df = pd.read_csv(
        RAW_CSV,
        dtype=dtypes,
        parse_dates=parse_dates,
        usecols=usecols,
        nrows=nrows,
    )
    return df


def memory_footprint(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column deep memory usage in MB, sorted descending."""
    mem = df.memory_usage(deep=True) / 1024**2
    out = (
        mem.drop(labels="Index", errors="ignore")
        .sort_values(ascending=False)
        .rename("mb")
        .to_frame()
    )
    out["pct"] = (out["mb"] / out["mb"].sum() * 100).round(1)
    return out.round(2)


# Backwards-compatible alias for the original notebook/pipeline entry point.
def load_data(path: str | None = None) -> pd.DataFrame:  # noqa: D401 - thin shim
    """Deprecated thin wrapper around :func:`load_raw` (kept for old imports)."""
    return load_raw()
