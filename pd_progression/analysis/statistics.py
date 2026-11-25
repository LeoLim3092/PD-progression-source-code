"""
Statistical tests and confidence intervals.

    Bootstrap               percentile confidence intervals over patients
    LongitudinalChange      2020 vs 2025 within each group (Figure 1)
    GroupComparison         one measure across the three groups (Figure 2)
    remove_iqr_outliers     the 1.5 x IQR rule, per visit (Figure 2)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from ..config import GROUP_COLUMN, GROUPS
from .columns import BiomarkerCatalog

Pair = Tuple[str, str]


# ===========================================================================
# Small helpers
# ===========================================================================

def significance_stars(p: float) -> str:
    """'***' p < 0.001, '**' p < 0.01, '*' p < 0.05, 'ns' otherwise."""
    if pd.isna(p):
        return ""
    for limit, mark in ((0.001, "***"), (0.01, "**"), (0.05, "*")):
        if p < limit:
            return mark
    return "ns"


def format_p(p: float) -> str:
    """'p < 0.001' or 'p = 0.035'."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def fdr_adjust(p_values: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjustment; missing p-values stay missing."""
    out = pd.Series(np.nan, index=p_values.index)
    valid = p_values.notna()
    if valid.any():
        out[valid] = multipletests(p_values[valid], method="fdr_bh")[1]
    return out


# ===========================================================================
# Bootstrap over patients
# ===========================================================================

class Bootstrap:
    """Percentile confidence intervals, resampling patients with replacement.

    The same seed is used for every interval, so results are reproducible.
    """

    def __init__(self, n_resamples: int, seed: int = 0):
        self.n_resamples = n_resamples
        self.seed = seed

    def _samples(self, n: int):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.n_resamples):
            yield rng.integers(0, n, n)

    def interval(self, metric: Callable, observed: np.ndarray,
                 predicted: np.ndarray) -> Tuple[float, float]:
        """95% CI of metric(observed, predicted). Resamples where the metric
        is undefined (e.g. only one class for an AUC) are skipped."""
        values = []
        for i in self._samples(len(observed)):
            try:
                values.append(metric(observed[i], predicted[i]))
            except ValueError:
                continue
        return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))

    def auc_difference(self, y: np.ndarray, score_a: np.ndarray,
                       score_b: np.ndarray) -> Tuple[float, float, float]:
        """95% CI of AUC(a) - AUC(b) on the same patients, and the share of
        resamples in which a is not better than b (a one-sided p-value)."""
        diffs = [roc_auc_score(y[i], score_a[i]) - roc_auc_score(y[i], score_b[i])
                 for i in self._samples(len(y)) if len(np.unique(y[i])) > 1]
        diffs = np.asarray(diffs)
        return (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)),
                float((diffs <= 0).mean()))


# ===========================================================================
# Figure 1: did each biomarker change between 2020 and 2025?
# ===========================================================================

class LongitudinalChange:
    """2020 vs 2025 within each clinical group, for every biomarker.

    The test follows the paired differences: a paired t-test when they look
    normal (Shapiro-Wilk p > alpha), a Wilcoxon signed-rank test otherwise.
    The effect size matches the test (Cohen's d or rank-biserial r).
    P-values are FDR-adjusted within each group.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha

    def run(self, cohort: pd.DataFrame) -> pd.DataFrame:
        catalog = BiomarkerCatalog(cohort.columns)
        rows = [self._test(group, base, catalog.modality(f"{base}_2020"),
                           cohort[cohort[GROUP_COLUMN] == group])
                for group in GROUPS for base in catalog.bases()]
        table = pd.DataFrame(rows)
        table["adjusted_p_value"] = table.groupby("group", group_keys=False)[
            "p_value"].apply(fdr_adjust)
        return table

    def _test(self, group: str, base: str, modality: str,
              rows: pd.DataFrame) -> Dict:
        before = rows[f"{base}_2020"].astype(float).to_numpy()
        after = rows[f"{base}_2025"].astype(float).to_numpy()
        diff = after - before
        normal = False
        if len(diff) >= 3 and np.std(diff) > 0:
            normal = stats.shapiro(diff)[1] > self.alpha
        if normal:
            test, (statistic, p) = "paired t-test", stats.ttest_rel(after, before)
            effect, effect_type = self.cohens_d(diff), "Cohen's d"
        else:
            test = "Wilcoxon signed-rank"
            try:
                statistic, p = stats.wilcoxon(after, before)
            except ValueError:                       # every difference is zero
                statistic, p = np.nan, 1.0
            effect, effect_type = self.rank_biserial(diff), "rank-biserial r"
        return {"group": group, "feature": base, "modality": modality,
                "n": len(rows), "mean_2020": before.mean(),
                "mean_2025": after.mean(), "test_used": test,
                "statistic": statistic, "p_value": p,
                "effect_size": effect, "effect_size_type": effect_type}

    @staticmethod
    def cohens_d(diff: np.ndarray) -> float:
        sd = diff.std(ddof=1)
        if sd == 0:
            return 0.0 if diff.mean() == 0 else np.nan
        return float(diff.mean() / sd)

    @staticmethod
    def rank_biserial(diff: np.ndarray) -> float:
        nonzero = diff[diff != 0]
        if len(nonzero) == 0:
            return np.nan
        ranks = stats.rankdata(np.abs(nonzero))
        up, down = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
        return float((up - down) / (up + down)) if up + down > 0 else np.nan


# ===========================================================================
# Figure 2: does a measure differ between the groups?
# ===========================================================================

@dataclass
class GroupComparisonResult:
    """All tests for one measure."""

    feature: str
    paired_p: Dict[str, float]                 # 2020 vs 2025, per group
    between_groups_p: Dict[str, float]         # ANOVA, per visit ('2020', '2025')
    pairwise_p: Dict[str, Dict[Pair, float]]   # Welch t-tests, per visit
    rate_of_change_p: float                    # group x time interaction
    changes: Dict[str, np.ndarray] = field(repr=False, default_factory=dict)

    def to_rows(self) -> List[Dict]:
        """One row per test, for the results table."""
        rows = [{"feature": self.feature, "test": "2020 vs 2025 (paired t-test)",
                 "groups": g, "p_value": p} for g, p in self.paired_p.items()]
        rows += [{"feature": self.feature, "test": f"between groups, {visit} (ANOVA)",
                  "groups": "all", "p_value": p}
                 for visit, p in self.between_groups_p.items()]
        rows += [{"feature": self.feature, "test": f"pairwise, {visit} (Welch t-test)",
                  "groups": f"{a} vs {b}", "p_value": p}
                 for visit, pairs in self.pairwise_p.items()
                 for (a, b), p in pairs.items()]
        rows.append({"feature": self.feature,
                     "test": "group x time (ANOVA on the change)",
                     "groups": "all", "p_value": self.rate_of_change_p})
        return rows


class GroupComparison:
    """One measure across the three groups, at each visit and over time.

    Pairwise comparisons are only made after a significant ANOVA, so that
    three unconditional tests do not inflate the false-positive rate.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha

    def run(self, data: pd.DataFrame, base: str) -> GroupComparisonResult:
        by_group = {g: data[data[GROUP_COLUMN] == g] for g in GROUPS}
        paired, changes = {}, {}
        for g, rows in by_group.items():
            both = rows[[f"{base}_2020", f"{base}_2025"]].dropna()
            change = both[f"{base}_2025"] - both[f"{base}_2020"]
            ok = len(both) >= 3 and np.std(change) > 0
            paired[g] = (float(stats.ttest_rel(both[f"{base}_2025"],
                                               both[f"{base}_2020"])[1])
                         if ok else np.nan)
            changes[g] = change.to_numpy()

        between, pairwise = {}, {}
        for visit in ("2020", "2025"):
            samples = {g: rows[f"{base}_{visit}"].dropna().to_numpy()
                       for g, rows in by_group.items()}
            between[visit] = self._anova(samples.values())
            pairwise[visit] = self._pairwise(samples, between[visit])

        return GroupComparisonResult(
            feature=base, paired_p=paired, between_groups_p=between,
            pairwise_p=pairwise, rate_of_change_p=self._anova(changes.values()),
            changes=changes)

    @staticmethod
    def _anova(samples) -> float:
        usable = [s for s in samples if len(s) >= 2 and np.std(s) > 0]
        return float(stats.f_oneway(*usable)[1]) if len(usable) >= 2 else np.nan

    def _pairwise(self, samples: Dict[str, np.ndarray], anova_p: float) -> Dict[Pair, float]:
        if pd.isna(anova_p) or anova_p >= self.alpha:
            return {}
        return {(a, b): float(stats.ttest_ind(samples[a], samples[b],
                                              equal_var=False)[1])
                for a, b in combinations(GROUPS, 2)
                if len(samples[a]) >= 2 and len(samples[b]) >= 2}


def remove_iqr_outliers(data: pd.DataFrame, bases: List[str]) -> pd.DataFrame:
    """Blank values outside 1.5 x IQR, separately for each visit's column."""
    out = data.copy()
    for base in bases:
        for column in (f"{base}_2020", f"{base}_2025"):
            q1, q3 = out[column].quantile([0.25, 0.75])
            spread = 1.5 * (q3 - q1)
            outside = (out[column] < q1 - spread) | (out[column] > q3 + spread)
            out.loc[outside, column] = np.nan
    return out
