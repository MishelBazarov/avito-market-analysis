"""Build processed artifacts from the raw CSV (run: python -m src.build_dataset).

Writes listings_features.parquet (EDA frame), models/text_pipeline.joblib and
model_dataset.parquet (numeric + text_svd + categoricals + target). Text features
are unsupervised so fitting on full data does not leak the target; target encoding
is fit out-of-fold inside TwoStageModel.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from src.config import (
    CFG,
    MODEL_CAT_FEATURES,
    MODEL_NUM_FEATURES,
    PROCESSED_DIR,
    TARGET,
    TEXT_SVD_COMPONENTS,
)
from src.features import engineer_features
from src.load_data import load_raw
from src.preprocess import clean
from src.text_features import TextPipeline

LISTINGS = PROCESSED_DIR / "listings_features.parquet"
MODELS_DIR = PROCESSED_DIR / "models"
TEXT_PIPE = MODELS_DIR / "text_pipeline.joblib"
MODEL_DATASET = PROCESSED_DIR / "model_dataset.parquet"
REPORT_JSON = PROCESSED_DIR / "cleaning_report.json"


def main() -> None:
    t0 = time.time()
    df = load_raw(nrows=None)
    df, report = clean(df)
    df = engineer_features(df)
    print(f"prepared {df.shape} in {time.time() - t0:.0f}s")
    print("cleaning report:", json.dumps(report, ensure_ascii=False))

    # 1) EDA artifact: keep everything except the raw image hash (title/description
    #    are retained for the text pipeline and any text-level EDA).
    df.drop(columns=[c for c in ["image"] if c in df.columns]).to_parquet(LISTINGS, index=False)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2) Text pipeline (unsupervised -> safe to fit on the full corpus).
    MODELS_DIR.mkdir(exist_ok=True)
    t = time.time()
    tp = TextPipeline(n_components=TEXT_SVD_COMPONENTS, seed=CFG.analysis.random_seed)
    text = tp.fit_transform(df).astype("float32")   # float32 halves the artifact size
    tp.save(TEXT_PIPE)
    print(f"text pipeline fit in {time.time() - t:.0f}s; "
          f"SVD explains {tp.explained_variance_ratio_.sum() * 100:.1f}% variance")

    # 3) Modelling dataset.
    base = df[MODEL_NUM_FEATURES + MODEL_CAT_FEATURES + ["price", "price_valid", TARGET]].copy()
    base["has_image"] = base["has_image"].astype("int8")
    base["is_weekend"] = base["is_weekend"].astype("int8")
    base["sold"] = (df[TARGET] > 0).astype("int8")
    model_df = pd.concat([base, text], axis=1)
    model_df.to_parquet(MODEL_DATASET, index=False)

    print(f"\nlistings_features: {df.shape}")
    print(f"model_dataset:     {model_df.shape}  "
          f"({MODEL_DATASET.stat().st_size / 1024**2:.0f} MB)")
    print(f"total: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
