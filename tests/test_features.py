"""Unit tests for src.features engineering."""
import numpy as np
import pandas as pd

from src.features import (
    add_image_features,
    add_param_depth,
    add_price_features,
    add_temporal_features,
    add_text_features,
)


def test_log_price_is_log1p():
    df = add_price_features(pd.DataFrame({"price": [0.0, np.e - 1]}))
    assert abs(df["log_price"].iloc[0] - 0.0) < 1e-9
    assert abs(df["log_price"].iloc[1] - 1.0) < 1e-9


def test_text_features_handle_missing():
    df = add_text_features(pd.DataFrame({
        "description": [None, "раз два три"],
        "title": ["заголовок", None],
    }))
    assert df["desc_len"].iloc[0] == 0
    assert df["desc_word_count"].iloc[1] == 3
    assert df["has_description"].tolist() == [False, True]
    assert df["title_len"].iloc[1] == 0


def test_image_feature_tracks_image_top_1():
    df = add_image_features(pd.DataFrame({"image_top_1": [1.0, np.nan, 5.0]}))
    assert df["has_image"].tolist() == [True, False, True]


def test_param_depth_counts_non_null_params():
    df = pd.DataFrame({
        "param_1": ["a", None, None],
        "param_2": ["b", "c", None],
        "param_3": [None, None, None],
    })
    out = add_param_depth(df)
    assert out["param_depth"].tolist() == [2, 1, 0]
    assert out["param_depth"].max() <= 3


def test_is_weekend_flag():
    # 2017-03-18 = Saturday, 2017-03-20 = Monday
    df = pd.DataFrame({"activation_date": pd.to_datetime(["2017-03-18", "2017-03-20"])})
    out = add_temporal_features(df)
    assert out["is_weekend"].tolist() == [True, False]
    assert out["dow"].tolist() == [5, 0]
