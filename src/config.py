"""Paths, schema and tunables loaded from configs/eda.yaml."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "eda.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


_CFG = _load_yaml(CONFIG_PATH)

RAW_CSV: Path = PROJECT_ROOT / _CFG["data"]["raw_csv"]
PROCESSED_DIR: Path = PROJECT_ROOT / _CFG["data"]["processed_dir"]
FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Column groups (Avito Demand Prediction schema)
ID_COLS = ["item_id", "user_id"]
TEXT_COLS = ["title", "description"]
# coarse to fine; missingness rises down the chain
HIERARCHY = ["parent_category_name", "category_name", "param_1", "param_2", "param_3"]
CATEGORICAL_COLS = ["region", "city", "user_type", *HIERARCHY]
NUMERIC_COLS = ["price", "item_seq_number", "image_top_1", "deal_probability"]
DATE_COL = "activation_date"
TARGET = "deal_probability"

# Feature lists shared by build_dataset, notebooks and predict
MODEL_NUM_FEATURES = [
    "log_price", "has_image", "desc_len", "desc_word_count", "title_len",
    "title_word_count", "param_depth", "item_seq_log", "user_n_listings_log",
    "dow", "is_weekend",
]
MODEL_CAT_FEATURES = [
    "region", "parent_category_name", "category_name", "param_1",
    "user_type", "image_top_1",
]
TEXT_SVD_COMPONENTS = 100
TEXT_SVD_FEATURES = [f"text_svd_{i}" for i in range(TEXT_SVD_COMPONENTS)]

# dtypes for memory-efficient loading (~0.8 GB)
DTYPES: dict[str, str] = {
    "item_id": "string",
    "user_id": "string",
    "region": "category",
    "city": "category",
    "parent_category_name": "category",
    "category_name": "category",
    "param_1": "category",
    "param_2": "category",
    "param_3": "category",
    "user_type": "category",
    "image": "string",
    "price": "float64",
    "item_seq_number": "float64",
    "image_top_1": "float64",
    "deal_probability": "float64",
}


@dataclass(frozen=True)
class CleaningConfig:
    price_min: float
    price_hard_max: float
    iqr_k: float
    winsor_upper_q: float


@dataclass(frozen=True)
class AnalysisConfig:
    top_n_categories: int
    top_n_regions: int
    stat_test_sample: int
    bh_alpha: float
    random_seed: int


@dataclass(frozen=True)
class PlottingConfig:
    palette: str
    context: str
    style: str
    fig_width: int
    fig_height: int
    dpi: int

    @property
    def figsize(self) -> tuple[int, int]:
        return (self.fig_width, self.fig_height)


@dataclass(frozen=True)
class Config:
    nrows: int | None
    cleaning: CleaningConfig
    analysis: AnalysisConfig
    plotting: PlottingConfig
    raw: dict[str, Any] = field(repr=False, default_factory=dict)


CFG = Config(
    nrows=_CFG["data"]["nrows"],
    cleaning=CleaningConfig(**_CFG["cleaning"]),
    analysis=AnalysisConfig(**_CFG["analysis"]),
    plotting=PlottingConfig(**_CFG["plotting"]),
    raw=_CFG,
)
