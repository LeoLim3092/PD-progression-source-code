"""
The three models of the study.

    DeltaUpdrsPredictionModel   LightGBM regression of the five-year change in
                                UPDRS III; its SHAP importances rank the
                                biomarkers
    UpdrsProgressionModel       one point per biomarker beyond its cut-off;
                                the score is the share of points (0 to 1)
    ClinicalModel               logistic regression on age, sex and H&Y stage

Each model is fitted on training patients only; evaluation.py does the
leave-one-out loop.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import StudyConfig


class DeltaUpdrsPredictionModel:
    """Predicts each patient's five-year change in UPDRS III."""

    def __init__(self, config: StudyConfig):
        self.config = config
        self.model: LGBMRegressor | None = None
        self.columns: List[str] = []

    def fit(self, X: pd.DataFrame, delta_updrs: np.ndarray) -> "DeltaUpdrsPredictionModel":
        self.columns = list(X.columns)
        self.model = LGBMRegressor(**self.config.prediction_model_params,
                                   random_state=self.config.random_seed,
                                   verbose=-1)
        self.model.fit(X.to_numpy(dtype=float), delta_updrs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.columns].to_numpy(dtype=float))

    def importance(self, X: pd.DataFrame) -> pd.Series:
        """Mean |SHAP value| of each input over the patients in X."""
        import shap
        values = shap.TreeExplainer(self.model).shap_values(
            X[self.columns].to_numpy(dtype=float))
        return pd.Series(np.abs(np.asarray(values)).mean(axis=0),
                         index=self.columns)


class UpdrsProgressionModel:
    """A points score over a fixed set of biomarkers.

    For each biomarker, fitted on training patients:
      direction  which way is worse: the sign of its correlation with ΔUPDRS III
      cut-off    the Youden-optimal threshold for progression, restricted so
                 that it flags between 20% and 80% of patients
    A patient gets one point per biomarker beyond its cut-off.
    """

    def __init__(self, config: StudyConfig, biomarkers: List[str]):
        self.config = config
        self.biomarkers = list(biomarkers)
        self.direction: Dict[str, float] = {}
        self.cutoff: Dict[str, float] = {}

    def fit(self, X: pd.DataFrame, delta_updrs: np.ndarray,
            progressed: np.ndarray) -> "UpdrsProgressionModel":
        floor = self.config.cutoff_percentile_floor
        for column in self.biomarkers:
            values = X[column].to_numpy(dtype=float)
            r = stats.pearsonr(values, delta_updrs)[0]
            sign = 1.0 if (np.isnan(r) or r >= 0) else -1.0
            oriented = sign * values                 # higher = worse
            fpr, tpr, thresholds = roc_curve(progressed, oriented)
            low, high = np.percentile(oriented, [floor, 100 - floor])
            allowed = (np.isfinite(thresholds) & (thresholds >= low)
                       & (thresholds <= high))
            if allowed.any():
                best = np.flatnonzero(allowed)[int(np.argmax((tpr - fpr)[allowed]))]
                cut = float(sign * thresholds[best])
            else:
                cut = float(np.median(values))
            self.direction[column], self.cutoff[column] = sign, cut
        return self

    def points(self, X: pd.DataFrame) -> np.ndarray:
        """Patients x biomarkers matrix of 0/1 points."""
        return np.column_stack([
            (self.direction[c] * (X[c].to_numpy(dtype=float) - self.cutoff[c]) > 0)
            .astype(float) for c in self.biomarkers])

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Share of the biomarkers beyond their cut-off (0 to 1)."""
        return self.points(X).mean(axis=1)

    def rule(self, column: str) -> str:
        """'> +1.23' or '< -4.5': when the biomarker scores a point."""
        mark = ">" if self.direction[column] > 0 else "<"
        return f"{mark} {self.cutoff[column]:+.4g}"


class ClinicalModel:
    """Probability of progression from age at onset, sex and H&Y stage."""

    def __init__(self, config: StudyConfig):
        self.config = config
        self.columns = list(config.clinical_covariates)
        self.model = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(max_iter=5000, C=0.1,
                                            class_weight="balanced",
                                            random_state=config.random_seed)),
        ])

    def fit(self, X: pd.DataFrame, progressed: np.ndarray) -> "ClinicalModel":
        self.model.fit(X[self.columns].to_numpy(dtype=float), progressed)
        return self

    def predict_probability(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.columns].to_numpy(dtype=float))[:, 1]
