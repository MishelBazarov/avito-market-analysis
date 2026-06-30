"""Two-stage demand model: classify deal (sold > 0), then regress its size.

Bundles the fitted target-encoding maps and both stages so save/load makes the
model usable from src/predict.py. Training uses out-of-fold target encoding,
inference uses means fitted on the full training set.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import TARGET
from src.encoding import fit_smoothed_means, target_encode_oof

_DEFAULT_CLF = {"max_iter": 300, "learning_rate": 0.1}
_DEFAULT_REG = {"max_iter": 300, "learning_rate": 0.1}


def _rmse(a, b) -> float:
    return float(np.sqrt(mean_squared_error(a, b)))


class TwoStageModel:
    def __init__(
        self,
        num_feats: list[str],
        cat_feats: list[str],
        target: str = TARGET,
        clf_params: dict | None = None,
        reg_params: dict | None = None,
        smoothing: float = 20.0,
        oof_splits: int = 5,
        seed: int = 42,
    ):
        self.num_feats = list(num_feats)
        self.cat_feats = list(cat_feats)
        self.target = target
        self.smoothing = smoothing
        self.oof_splits = oof_splits
        self.seed = seed
        self.clf = HistGradientBoostingClassifier(random_state=seed, **(clf_params or _DEFAULT_CLF))
        self.reg = HistGradientBoostingRegressor(random_state=seed, **(reg_params or _DEFAULT_REG))
        self.te_maps_: dict[str, pd.Series] = {}
        self.te_global_: dict[str, float] = {}

    @property
    def feats(self) -> list[str]:
        return self.num_feats + [f"{c}_te" for c in self.cat_feats]

    def _encode_fit_oof(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.cat_feats:
            out[f"{c}_te"] = target_encode_oof(
                df, c, self.target, self.oof_splits, self.smoothing, self.seed
            ).to_numpy()
            means, gm = fit_smoothed_means(df[c], df[self.target], self.smoothing)
            self.te_maps_[c] = means
            self.te_global_[c] = gm
        return out

    def _encode_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for c in self.cat_feats:
            # astype(object) strips categorical dtype so the mapped result is a
            # plain float Series; unseen categories map to NaN -> global mean.
            mapped = pd.to_numeric(df[c].astype(object).map(self.te_maps_[c]), errors="coerce")
            out[f"{c}_te"] = mapped.fillna(self.te_global_[c]).to_numpy()
        return out

    def fit(self, df: pd.DataFrame) -> TwoStageModel:
        enc = self._encode_fit_oof(df)
        y = df[self.target]
        sold = y > 0
        self.clf.fit(enc[self.feats], sold)
        self.reg.fit(enc.loc[sold, self.feats], y[sold])
        return self

    def transform_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Model-ready feature matrix (target-encoded), e.g. for SHAP / importance."""
        return self._encode_transform(df)[self.feats]

    def predict_stages(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        enc = self._encode_transform(df)
        p1 = self.clf.predict_proba(enc[self.feats])[:, 1]
        p2 = np.clip(self.reg.predict(enc[self.feats]), 1e-6, 1)
        return p1, p2

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        p1, p2 = self.predict_stages(df)
        return np.clip(p1 * p2, 0, 1)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> TwoStageModel:
        return joblib.load(path)


def cross_validate_two_stage(
    df: pd.DataFrame,
    num_feats: list[str],
    cat_feats: list[str],
    target: str = TARGET,
    n_splits: int = 5,
    seed: int = 42,
    clf_params: dict | None = None,
    reg_params: dict | None = None,
) -> dict:
    """Stratified K-Fold CV of the whole pipeline (encoding refit inside each fold)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rmses, aucs = [], []
    for tr_i, va_i in skf.split(df, df[target] > 0):
        tr, va = df.iloc[tr_i], df.iloc[va_i]
        model = TwoStageModel(
            num_feats, cat_feats, target, clf_params, reg_params, seed=seed
        ).fit(tr)
        p1, p2 = model.predict_stages(va)
        rmses.append(_rmse(va[target], np.clip(p1 * p2, 0, 1)))
        aucs.append(roc_auc_score(va[target] > 0, p1))
    return {
        "rmse_mean": float(np.mean(rmses)), "rmse_std": float(np.std(rmses)),
        "auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
        "rmse_folds": rmses, "auc_folds": aucs,
    }


def run_optuna(
    train_df: pd.DataFrame,
    num_feats: list[str],
    cat_feats: list[str],
    target: str = TARGET,
    n_trials: int = 30,
    seed: int = 42,
    valid_frac: float = 0.25,
):
    """Tune the stage-1 classifier (maximise ROC-AUC) on an internal validation split."""
    import optuna

    from src.encoding import encode_train_test

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr, va = train_test_split(train_df, test_size=valid_frac, random_state=seed,
                              stratify=train_df[target] > 0)
    tr, va = encode_train_test(tr, va, cat_feats, target, seed=seed)
    feats = num_feats + [f"{c}_te" for c in cat_feats]

    def objective(trial):
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            max_iter=trial.suggest_int("max_iter", 150, 500),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 15, 63),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 200),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10, log=True),
        )
        m = HistGradientBoostingClassifier(random_state=seed, **params)
        m.fit(tr[feats], tr[target] > 0)
        return roc_auc_score(va[target] > 0, m.predict_proba(va[feats])[:, 1])

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study


def save_run_report(metrics: dict, params: dict, path: str | Path, study=None) -> None:
    """Lightweight experiment tracking: dump metrics+params to JSON and Optuna trials to parquet."""
    path = Path(path)
    report = {"timestamp": datetime.now().isoformat(timespec="seconds"),
              "params": params, "metrics": metrics}
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if study is not None:
        study.trials_dataframe().to_parquet(path.parent / "optuna_trials.parquet", index=False)
