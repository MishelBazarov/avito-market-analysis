"""Unit tests for src.encoding leakage-safe target encoding."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.encoding import (
    encode_train_test,
    fit_smoothed_means,
    target_encode_naive,
    target_encode_oof,
)


def _synthetic(n=2000, n_cat=50, seed=0):
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, n_cat, n)
    y = (cat / n_cat + rng.normal(0, 0.1, n)).clip(0, 1)
    return pd.DataFrame({"c": pd.Categorical(cat), "y": y})


def test_smoothing_shrinks_rare_category_toward_global_mean():
    df = pd.DataFrame({"c": pd.Categorical(["a", "b", "b", "b", "b"]),
                       "y": [1.0, 0.0, 0.0, 0.0, 0.0]})
    means, gm = fit_smoothed_means(df["c"], df["y"], smoothing=10.0)
    # 'a' has a single obs with mean 1.0; smoothing must pull it well below 1 toward gm
    assert gm < means["a"] < 1.0


def test_naive_encoding_leaks_more_than_oof():
    df = _synthetic()
    oof = target_encode_oof(df, "c", "y")
    naive = target_encode_naive(df, "c", "y")
    r_oof = abs(spearmanr(oof, df["y"]).statistic)
    r_naive = abs(spearmanr(naive, df["y"]).statistic)
    # naive sees each row's own target -> at least as correlated (here: more)
    assert r_naive >= r_oof


def test_encode_train_test_adds_columns_without_nan():
    df = _synthetic()
    train, test = df.iloc[:1500], df.iloc[1500:]
    tr, te = encode_train_test(train, test, ["c"], "y")
    assert "c_te" in tr.columns and "c_te" in te.columns
    assert not tr["c_te"].isna().any()
    assert not te["c_te"].isna().any()


def test_oof_length_matches_input():
    df = _synthetic()
    oof = target_encode_oof(df, "c", "y")
    assert len(oof) == len(df)
    assert oof.index.equals(df.index)
