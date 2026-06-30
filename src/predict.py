"""CLI inference: score new listings with the trained two-stage model.

    python -m src.predict --input new_listings.csv --output predictions.csv

Input is a raw-schema CSV (train.csv columns, with or without deal_probability);
output is item_id + predicted deal_probability. Note: user_n_listings is computed
within the input batch, so for small batches it differs from training-time counts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATE_COL, DTYPES, PROCESSED_DIR
from src.features import engineer_features
from src.model import TwoStageModel
from src.text_features import TextPipeline

TEXT_PIPE_PATH = PROCESSED_DIR / "models" / "text_pipeline.joblib"
MODEL_PATH = PROCESSED_DIR / "models" / "two_stage_model.joblib"


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read a raw-schema CSV, applying known dtypes for columns that are present."""
    cols = pd.read_csv(path, nrows=0).columns
    dtypes = {c: t for c, t in DTYPES.items() if c in cols}
    parse_dates = [DATE_COL] if DATE_COL in cols else None
    return pd.read_csv(path, dtype=dtypes, parse_dates=parse_dates)


def build_features(df_raw: pd.DataFrame, text_pipe: TextPipeline) -> pd.DataFrame:
    df = engineer_features(df_raw)
    df["has_image"] = df["has_image"].astype("int8")
    df["is_weekend"] = df["is_weekend"].astype("int8")
    text = text_pipe.transform(df)
    return pd.concat([df, text], axis=1)


def predict_frame(
    df_raw: pd.DataFrame, text_pipe: TextPipeline, model: TwoStageModel
) -> pd.DataFrame:
    feats = build_features(df_raw, text_pipe)
    preds = model.predict(feats)
    item_id = df_raw["item_id"] if "item_id" in df_raw.columns else pd.RangeIndex(len(df_raw))
    return pd.DataFrame({"item_id": item_id, "deal_probability": preds})


def main() -> None:
    ap = argparse.ArgumentParser(description="Score new Avito listings.")
    ap.add_argument("--input", required=True, help="raw-schema CSV of listings")
    ap.add_argument("--output", required=True, help="where to write predictions CSV")
    args = ap.parse_args()

    text_pipe = TextPipeline.load(TEXT_PIPE_PATH)
    model = TwoStageModel.load(MODEL_PATH)

    df_raw = read_raw(args.input)
    out = predict_frame(df_raw, text_pipe, model)
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out):,} predictions to {args.output}".replace(",", " "))


if __name__ == "__main__":
    main()
