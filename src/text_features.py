"""Text features from title + description: TF-IDF then TruncatedSVD (LSA).

SVD compresses the sparse TF-IDF matrix to n_components dense columns
(text_svd_0..k) usable by HistGradientBoosting. Both steps are unsupervised, so
fitting on the full dataset does not leak the target.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


class TextPipeline:
    def __init__(
        self,
        max_features: int = 50_000,
        n_components: int = 100,
        min_df: int = 5,
        seed: int = 42,
    ):
        self.n_components = n_components
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, sublinear_tf=True, min_df=min_df
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=seed)

    @staticmethod
    def _combine(df: pd.DataFrame) -> pd.Series:
        title = df["title"].astype("string").fillna("")
        desc = df["description"].astype("string").fillna("")
        return (title + " " + desc).astype(str)

    def _frame(self, mat, index) -> pd.DataFrame:
        cols = [f"text_svd_{i}" for i in range(self.n_components)]
        return pd.DataFrame(mat, columns=cols, index=index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        tfidf = self.vectorizer.fit_transform(self._combine(df))
        svd = self.svd.fit_transform(tfidf)
        return self._frame(svd, df.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        tfidf = self.vectorizer.transform(self._combine(df))
        svd = self.svd.transform(tfidf)
        return self._frame(svd, df.index)

    @property
    def feature_names(self) -> list[str]:
        return [f"text_svd_{i}" for i in range(self.n_components)]

    @property
    def explained_variance_ratio_(self):
        return self.svd.explained_variance_ratio_

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> TextPipeline:
        return joblib.load(path)
