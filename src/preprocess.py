"""Cleaning of Avito listings.

Rows are flagged, not dropped: price_valid (hard bound, price in (0, 1e9]) and
price_outlier (per-category Tukey fence on log-price). Log space is used because
price is right-skewed even within a single category.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import CFG


def add_price_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``price_valid`` (hard validity bound). Non-mutating."""
    c = CFG.cleaning
    out = df.copy()
    price = out["price"]
    out["price_valid"] = (
        price.notna()
        & (price >= c.price_min)
        & (price <= c.price_hard_max)
    )
    return out


def flag_category_outliers(
    df: pd.DataFrame,
    group_col: str = "category_name",
    value_col: str = "price",
    k: float | None = None,
) -> pd.Series:
    """Boolean Series: per-category Tukey outlier flag on log-price.

    Outliers are computed only among hard-valid prices; invalid/NaN rows are
    ``False``. ``k`` defaults to ``CFG.cleaning.iqr_k`` (1.5).
    """
    k = CFG.cleaning.iqr_k if k is None else k
    flag = pd.Series(False, index=df.index)

    valid = df["price_valid"] if "price_valid" in df.columns else df[value_col].notna()
    work = df.loc[valid, [group_col, value_col]]
    logp = np.log1p(work[value_col])

    grouped = logp.groupby(work[group_col], observed=True)
    q1 = grouped.quantile(0.25)
    q3 = grouped.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr

    row_lower = work[group_col].map(lower)
    row_upper = work[group_col].map(upper)
    flag.loc[work.index] = (logp < row_lower) | (logp > row_upper)
    return flag


def winsorize(series: pd.Series, lower_q: float = 0.0, upper_q: float | None = None) -> pd.Series:
    """Clip a numeric series to the given quantile bounds (caps, does not drop)."""
    upper_q = CFG.cleaning.winsor_upper_q if upper_q is None else upper_q
    lo = series.quantile(lower_q) if lower_q > 0 else None
    hi = series.quantile(upper_q) if upper_q < 1 else None
    return series.clip(lower=lo, upper=hi)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Run the full flagging pipeline and return ``(df_with_flags, report)``.

    ``report`` carries the row accounting so the notebook can render an auditable
    cleaning funnel instead of an unexplained ``df.shape`` drop.
    """
    out = add_price_flags(df)
    out["price_outlier"] = flag_category_outliers(out)

    n = len(out)
    n_price_na = int(out["price"].isna().sum())
    n_nonpos = int(((out["price"] <= 0)).sum())
    n_over_max = int((out["price"] > CFG.cleaning.price_hard_max).sum())
    n_valid = int(out["price_valid"].sum())
    n_outlier = int(out["price_outlier"].sum())
    n_analysis = int((out["price_valid"] & ~out["price_outlier"]).sum())

    report = {
        "rows_total": n,
        "price_missing": n_price_na,
        "price_non_positive": n_nonpos,
        "price_over_hard_max": n_over_max,
        "price_valid": n_valid,
        "price_valid_pct": round(n_valid / n * 100, 2),
        "category_outliers": n_outlier,
        "category_outliers_pct_of_valid": round(n_outlier / max(n_valid, 1) * 100, 2),
        "rows_for_price_analysis": n_analysis,
        "rows_for_price_analysis_pct": round(n_analysis / n * 100, 2),
    }
    return out, report


def price_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Subset for price distribution/category work: hard-valid and not an outlier.

    Expects flags from :func:`clean` to be present.
    """
    return df[df["price_valid"] & ~df["price_outlier"]].copy()
