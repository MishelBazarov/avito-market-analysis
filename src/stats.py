"""Statistical tests with effect sizes and Benjamini-Hochberg correction.

Effect sizes are reported alongside p-values because at N ~ 1.4M every test is
significant; tests run on a capped sub-sample (CFG.analysis.stat_test_sample).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.config import CFG


def interpret_epsilon_sq(eps2: float) -> str:
    """Cohen-style bands for epsilon-squared / eta-squared."""
    a = abs(eps2)
    if a < 0.01:
        return "negligible"
    if a < 0.06:
        return "small"
    if a < 0.14:
        return "medium"
    return "large"


def interpret_r(r: float) -> str:
    """Cohen bands for a correlation-type effect size (|r|)."""
    a = abs(r)
    if a < 0.1:
        return "negligible"
    if a < 0.3:
        return "small"
    if a < 0.5:
        return "medium"
    return "large"


def interpret_cramers_v(v: float) -> str:
    if v < 0.1:
        return "negligible"
    if v < 0.2:
        return "weak"
    if v < 0.4:
        return "moderate"
    return "strong"


@dataclass
class KruskalResult:
    H: float
    p_value: float
    dof: int
    n: int
    k_groups: int
    epsilon_sq: float
    effect: str

    def as_row(self) -> dict:
        return {
            "H": round(self.H, 2),
            "p_value": self.p_value,
            "dof": self.dof,
            "n": self.n,
            "k_groups": self.k_groups,
            "epsilon_sq": round(self.epsilon_sq, 4),
            "effect": self.effect,
        }


def kruskal_by_group(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    min_group_size: int = 30,
) -> KruskalResult:
    """Kruskal-Wallis H across groups, with epsilon-squared effect size.

    epsilon^2 = H / (n - 1), bounded in [0, 1] (Tomczak & Tomczak, 2014).
    Groups smaller than ``min_group_size`` are dropped to keep ranks stable.
    """
    work = df[[value_col, group_col]].dropna()
    sizes = work.groupby(group_col, observed=True)[value_col].transform("size")
    work = work[sizes >= min_group_size]

    samples = [g[value_col].to_numpy() for _, g in work.groupby(group_col, observed=True)]
    k = len(samples)
    n = sum(len(s) for s in samples)
    H, p = stats.kruskal(*samples)
    eps2 = H / (n - 1)
    return KruskalResult(
        H=float(H), p_value=float(p), dof=k - 1, n=n, k_groups=k,
        epsilon_sq=float(eps2), effect=interpret_epsilon_sq(eps2),
    )


def pairwise_mannwhitney(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    groups: list | None = None,
    alpha: float | None = None,
    sample_per_group: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """All pairwise Mann-Whitney U tests with BH-corrected p-values.

    Effect size = rank-biserial correlation r = 1 - 2U / (n1 n2), where U is the
    statistic for group A; sign shows direction (A > B when r > 0). Each group is
    optionally down-sampled to ``sample_per_group`` for tractable, meaningful tests.
    """
    alpha = CFG.analysis.bh_alpha if alpha is None else alpha
    seed = CFG.analysis.random_seed if seed is None else seed
    rng = np.random.default_rng(seed)

    work = df[[value_col, group_col]].dropna()
    if groups is None:
        groups = work[group_col].value_counts().index.tolist()

    series_by_group: dict = {}
    for g in groups:
        vals = work.loc[work[group_col] == g, value_col].to_numpy()
        if sample_per_group and len(vals) > sample_per_group:
            vals = rng.choice(vals, sample_per_group, replace=False)
        series_by_group[g] = vals

    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            a, b = groups[i], groups[j]
            xa, xb = series_by_group[a], series_by_group[b]
            U, p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
            rbc = 1 - (2 * U) / (len(xa) * len(xb))
            rows.append({
                "group_a": a, "group_b": b,
                "median_a": float(np.median(xa)), "median_b": float(np.median(xb)),
                "U": float(U), "p_raw": float(p),
                "rank_biserial": float(rbc), "effect": interpret_r(rbc),
            })

    out = pd.DataFrame(rows)
    if len(out):
        reject, p_adj, _, _ = multipletests(out["p_raw"], alpha=alpha, method="fdr_bh")
        out["p_bh"] = p_adj
        out["significant"] = reject
    return out.sort_values("rank_biserial", key=lambda s: s.abs(), ascending=False)


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013). 0 = independent, 1 = perfect."""
    confusion = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(confusion, correction=False)[0]
    n = confusion.to_numpy().sum()
    phi2 = chi2 / n
    r, k = confusion.shape
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def correlation_with_target(
    df: pd.DataFrame,
    target: str,
    cols: list[str],
    method: str = "spearman",
) -> pd.DataFrame:
    """Correlation of each column with the target, sorted by |rho|, with effect bands."""
    rows = []
    for c in cols:
        if c == target:
            continue
        pair = df[[c, target]].dropna()
        if pair[c].nunique() < 2:
            continue
        if method == "spearman":
            rho, p = stats.spearmanr(pair[c], pair[target])
        else:
            rho, p = stats.pearsonr(pair[c], pair[target])
        rows.append({
            "feature": c, "rho": float(rho), "p_value": float(p),
            "abs_rho": abs(float(rho)), "effect": interpret_r(rho), "n": len(pair),
        })
    return pd.DataFrame(rows).sort_values("abs_rho", ascending=False).reset_index(drop=True)
