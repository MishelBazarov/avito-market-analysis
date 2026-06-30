"""Structural, leakage-free features (per row or non-target aggregates).
Target encoding is handled separately in src/encoding.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HIERARCHY


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_price"] = np.log1p(out["price"])
    return out


def add_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Title/description length and word counts. Missing text -> 0 length."""
    out = df.copy()
    desc = out["description"].astype("string")
    title = out["title"].astype("string")

    out["has_description"] = desc.notna()
    out["desc_len"] = desc.str.len().fillna(0).astype("int32")
    out["desc_word_count"] = desc.fillna("").str.split().str.len().astype("int32")
    out["title_len"] = title.str.len().fillna(0).astype("int32")
    out["title_word_count"] = title.fillna("").str.split().str.len().astype("int32")
    return out


def add_image_features(df: pd.DataFrame) -> pd.DataFrame:
    """has_image: image and image_top_1 are missing together (7.49%)."""
    out = df.copy()
    out["has_image"] = out["image_top_1"].notna()
    return out


def add_param_depth(df: pd.DataFrame) -> pd.DataFrame:
    """Number of non-null params (0-3): a proxy for listing completeness."""
    out = df.copy()
    param_cols = [c for c in HIERARCHY if c.startswith("param_")]
    out["param_depth"] = out[param_cols].notna().sum(axis=1).astype("int8")
    return out


def add_seq_features(df: pd.DataFrame) -> pd.DataFrame:
    """item_seq_number = how many ads this user had posted before; very heavy-tailed."""
    out = df.copy()
    out["item_seq_log"] = np.log1p(out["item_seq_number"])
    return out


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["activation_date"]
    out["dow"] = d.dt.dayofweek.astype("int8")        # 0 = Monday
    out["dow_name"] = d.dt.day_name()
    out["is_weekend"] = (out["dow"] >= 5)
    out["day"] = d.dt.normalize()
    return out


def add_user_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Per-user listing volume (771k users, ~2 ads each on average)."""
    out = df.copy()
    counts = out.groupby("user_id", observed=True)["item_id"].transform("size")
    out["user_n_listings"] = counts.astype("int32")
    out["user_n_listings_log"] = np.log1p(out["user_n_listings"])
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full leakage-free feature pipeline in order."""
    out = df
    for step in (
        add_price_features,
        add_text_features,
        add_image_features,
        add_param_depth,
        add_seq_features,
        add_temporal_features,
        add_user_aggregates,
    ):
        out = step(out)
    return out
