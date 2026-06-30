"""Leakage-safe target encoding for high-cardinality categoricals.

One-hot is infeasible (city 1733 levels, image_top_1 3062), so categories are
encoded by their smoothed mean target: enc = (n*cat_mean + m*global) / (n + m).
Training uses out-of-fold encoding (no row sees its own target); inference maps
smoothed means fitted on the full training set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def fit_smoothed_means(
    categories: pd.Series,
    target: pd.Series,
    smoothing: float,
    global_mean: float | None = None,
) -> tuple[pd.Series, float]:
    """Return (smoothed category->encoding map, global_mean) fitted on given data."""
    global_mean = target.mean() if global_mean is None else global_mean
    agg = target.groupby(categories, observed=True).agg(["mean", "count"])
    means = (agg["count"] * agg["mean"] + smoothing * global_mean) / (agg["count"] + smoothing)
    return means, global_mean


def target_encode_oof(
    df: pd.DataFrame,
    col: str,
    target_col: str,
    n_splits: int = 5,
    smoothing: float = 20.0,
    seed: int = 42,
) -> pd.Series:
    """Out-of-fold smoothed target encoding of ``col`` (no row sees its own target)."""
    y = df[target_col].to_numpy()
    cats = df[col].to_numpy()
    global_mean = y.mean()
    oof = np.full(len(df), np.nan)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, val_idx in kf.split(df):
        means, gm = fit_smoothed_means(
            pd.Series(cats[tr_idx]), pd.Series(y[tr_idx]), smoothing, global_mean
        )
        mapped = pd.Series(cats[val_idx]).map(means).fillna(gm).to_numpy()
        oof[val_idx] = mapped
    return pd.Series(oof, index=df.index, name=f"{col}_te")


def target_encode_naive(
    df: pd.DataFrame, col: str, target_col: str, smoothing: float = 20.0
) -> pd.Series:
    """Leaky full-data encoding. Provided ONLY to demonstrate the leak vs OOF."""
    means, gm = fit_smoothed_means(df[col], df[target_col], smoothing)
    return df[col].map(means).fillna(gm).rename(f"{col}_te_naive")


def encode_train_test(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cols: list[str],
    target_col: str,
    n_splits: int = 5,
    smoothing: float = 20.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ``<col>_te`` columns to copies of train/test without leakage.

    Train uses out-of-fold encodings; test uses smoothed means fitted on the full
    train set. The train/test boundary is never crossed, so test statistics never
    influence training rows and vice versa.
    """
    tr, te = train.copy(), test.copy()
    for c in cols:
        tr[f"{c}_te"] = target_encode_oof(
            train, c, target_col, n_splits, smoothing, seed
        ).to_numpy()
        means, gm = fit_smoothed_means(train[c], train[target_col], smoothing)
        te[f"{c}_te"] = te[c].map(means).fillna(gm).to_numpy()
    return tr, te
