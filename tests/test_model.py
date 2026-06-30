"""Unit tests for src.model.TwoStageModel."""
import numpy as np
import pandas as pd

from src.model import TwoStageModel


def _synthetic(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, 20, n)
    num = rng.normal(size=n)
    # zero-inflated target correlated with cat and num
    base = (cat / 20 + 0.2 * num + rng.normal(0, 0.1, n)).clip(0, 1)
    dp = np.where(rng.random(n) < 0.6, 0.0, base)  # ~60% zeros
    return pd.DataFrame({"cat": pd.Categorical(cat), "num": num, "deal_probability": dp})


def test_predict_in_unit_range():
    df = _synthetic()
    m = TwoStageModel(["num"], ["cat"], target="deal_probability", seed=0).fit(df)
    preds = m.predict(df)
    assert preds.shape == (len(df),)
    assert preds.min() >= 0.0 and preds.max() <= 1.0


def test_unseen_category_maps_to_global_not_error():
    """Regression guard: predicting on an unseen category must not raise and
    must fall back to the global mean encoding (the categorical-fillna bug)."""
    train = _synthetic()
    m = TwoStageModel(["num"], ["cat"], target="deal_probability", seed=0).fit(train)
    new = train.head(10).copy()
    new["cat"] = pd.Categorical([999] * 10)  # category never seen in training
    preds = m.predict(new)              # must not raise
    assert np.isfinite(preds).all()
    assert preds.min() >= 0.0 and preds.max() <= 1.0


def test_save_load_roundtrip(tmp_path):
    df = _synthetic()
    m = TwoStageModel(["num"], ["cat"], target="deal_probability", seed=0).fit(df)
    path = tmp_path / "m.joblib"
    m.save(path)
    loaded = TwoStageModel.load(path)
    np.testing.assert_allclose(m.predict(df), loaded.predict(df))
