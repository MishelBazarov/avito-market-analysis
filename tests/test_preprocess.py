"""Unit tests for src.preprocess cleaning logic."""
import numpy as np
import pandas as pd

from src.preprocess import add_price_flags, clean, flag_category_outliers, winsorize


def _toy():
    # prices: valid, valid, zero, negative, nan, way-too-big, valid, just-over-hard-max
    return pd.DataFrame({
        "price": [100.0, 200.0, 0.0, -5.0, np.nan, 1e12, 150.0, 1e9 + 1],
        "category_name": ["a", "a", "a", "a", "a", "a", "b", "b"],
    })


def test_add_price_flags_marks_only_valid():
    df = add_price_flags(_toy())
    assert df["price_valid"].tolist() == [True, True, False, False, False, False, True, False]


def test_add_price_flags_does_not_mutate_input():
    src = _toy()
    add_price_flags(src)
    assert "price_valid" not in src.columns


def test_flag_category_outliers_returns_bool_series_no_invalid_flagged():
    df = add_price_flags(_toy())
    flags = flag_category_outliers(df)
    assert flags.dtype == bool
    # invalid prices must never be flagged as statistical outliers
    assert not flags[~df["price_valid"]].any()


def test_winsorize_caps_upper_tail():
    s = pd.Series(range(100))
    w = winsorize(s, upper_q=0.9)
    assert w.max() <= s.quantile(0.9) + 1e-9
    assert w.min() == s.min()


def test_clean_returns_report_and_flags():
    df, report = clean(_toy())
    assert {"price_outlier", "price_valid"}.issubset(df.columns)
    for key in ["rows_total", "price_valid", "category_outliers", "rows_for_price_analysis"]:
        assert key in report
    assert report["rows_total"] == len(df)
    assert report["price_valid"] == 3
