"""
Leave-one-out evaluation of the three models.

Each patient is predicted by models fitted on all the other patients.

Pass 1, for every left-out patient:
  - fit the ΔUPDRS III prediction model (all 48 biomarker inputs + age, sex,
    H&Y) and predict the left-out patient
  - fit the same model on age, sex and H&Y only, for comparison
  - record the 10 biomarkers with the highest SHAP importance
  - score the left-out patient with a UPDRS progression model built on those
    10 ("strict validation": the panel is chosen without the patient)

The fixed panel is then the 10 biomarkers chosen most often across pass 1.

Pass 2, for every left-out patient:
  - UPDRS progression model on the fixed panel, cut-offs fitted without the
    patient
  - clinical model (age, sex, H&Y)

The fixed-panel results are optimistic: all patients helped choose the panel.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut

from ..config import (CLINICAL_MODEL, GROUP_COLUMN, OUTCOME, PREDICTION_MODEL,
                      PROGRESSION_MODEL, StudyConfig)
from ..tools.console import Console
from .columns import BiomarkerCatalog
from .models import ClinicalModel, DeltaUpdrsPredictionModel, UpdrsProgressionModel
from .statistics import Bootstrap


@dataclass
class ModelResults:
    """Everything the figures and the report need from the model evaluation.

    patient_scores is patient-level: never commit or publish it.
    """

    prediction_performance: pd.DataFrame
    classification_performance: pd.DataFrame
    selection_frequency: pd.DataFrame
    panel: pd.DataFrame
    operating_points: pd.DataFrame
    patient_scores: pd.DataFrame

    FILES = {
        "prediction_performance": "model_prediction_performance.csv",
        "classification_performance": "model_classification_performance.csv",
        "selection_frequency": "panel_selection_frequency.csv",
        "panel": "panel_cutoffs.csv",
        "operating_points": "progression_model_operating_points.csv",
        "patient_scores": "patient_scores.csv",
    }

    def save(self, tables_dir: Path, patient_dir: Path) -> None:
        for f in fields(self):
            folder = patient_dir if f.name == "patient_scores" else tables_dir
            getattr(self, f.name).to_csv(folder / self.FILES[f.name], index=False)

    @classmethod
    def load(cls, tables_dir: Path, patient_dir: Path) -> "ModelResults":
        return cls(**{
            f.name: pd.read_csv((patient_dir if f.name == "patient_scores"
                                 else tables_dir) / cls.FILES[f.name])
            for f in fields(cls)})


class LeaveOneOutStudy:
    """Runs pass 1 and pass 2 (see the module docstring) and scores them."""

    def __init__(self, config: StudyConfig, console: Console):
        self.config = config
        self.console = console
        self.bootstrap = Bootstrap(config.n_bootstrap)

    # ---- inputs -----------------------------------------------------------
    def _inputs(self, cohort: pd.DataFrame):
        catalog = BiomarkerCatalog(cohort.columns)
        biomarkers = catalog.changes() + catalog.levels_2020()
        covariates = list(self.config.clinical_covariates)
        X = cohort[biomarkers + covariates].astype(float)
        if X.isna().any().any():
            raise ValueError("model inputs contain missing values; "
                             "use the complete-case cohort")
        delta = cohort[OUTCOME].to_numpy(dtype=float)
        progressed = (delta >= self.config.progression_threshold).astype(int)
        return catalog, biomarkers, covariates, X, delta, progressed

    # ---- the study ----------------------------------------------------------
    def run(self, cohort: pd.DataFrame) -> ModelResults:
        catalog, biomarkers, covariates, X, delta, progressed = self._inputs(cohort)
        n = len(X)
        self.console.info(f"models: n = {n} ({int(progressed.sum())} progressed); "
                          f"{len(biomarkers)} biomarker inputs + "
                          f"{len(covariates)} clinical")
        folds = list(LeaveOneOut().split(X))

        # pass 1 ---------------------------------------------------------------
        predicted = {"full": np.full(n, np.nan), "clinical": np.full(n, np.nan)}
        strict_score = np.full(n, np.nan)
        chosen, importance_sum = Counter(), defaultdict(float)
        for train, test in folds:
            X_train, X_test = X.iloc[train], X.iloc[test]
            model = DeltaUpdrsPredictionModel(self.config).fit(X_train, delta[train])
            predicted["full"][test] = model.predict(X_test)
            importance = model.importance(X_train)
            for column, value in importance.items():
                importance_sum[column] += value
            top = list(importance[biomarkers].sort_values(ascending=False)
                       .index[:self.config.panel_size])
            chosen.update(top)

            clinical_only = DeltaUpdrsPredictionModel(self.config).fit(
                X_train[covariates], delta[train])
            predicted["clinical"][test] = clinical_only.predict(X_test)

            fold_panel = UpdrsProgressionModel(self.config, top).fit(
                X_train, delta[train], progressed[train])
            strict_score[test] = fold_panel.score(X_test)
        self.console.info(f"pass 1 done: {n} leave-one-out fits")

        selection = self._selection_table(catalog, biomarkers, chosen,
                                          importance_sum, n)
        panel = list(selection.feature[selection.in_panel])

        # pass 2 ---------------------------------------------------------------
        fixed_score, clinical_probability = np.full(n, np.nan), np.full(n, np.nan)
        fold_cutoffs = {c: [] for c in panel}
        for train, test in folds:
            X_train, X_test = X.iloc[train], X.iloc[test]
            score = UpdrsProgressionModel(self.config, panel).fit(
                X_train, delta[train], progressed[train])
            fixed_score[test] = score.score(X_test)
            for c in panel:
                fold_cutoffs[c].append(score.cutoff[c])
            clinical_probability[test] = ClinicalModel(self.config).fit(
                X_train, progressed[train]).predict_probability(X_test)
        self.console.info("pass 2 done: fixed panel and clinical model")

        all_patients = UpdrsProgressionModel(self.config, panel).fit(
            X, delta, progressed)
        scores = {"fixed": fixed_score, "strict": strict_score,
                  "clinical": clinical_probability}
        return ModelResults(
            prediction_performance=self._prediction_table(delta, predicted),
            classification_performance=self._classification_table(progressed, scores),
            selection_frequency=selection,
            panel=self._panel_table(catalog, selection, all_patients, X,
                                    fold_cutoffs),
            operating_points=self._operating_points(progressed, fixed_score,
                                                    len(panel)),
            patient_scores=pd.DataFrame({
                "group": cohort[GROUP_COLUMN], "observed_delta_updrs": delta,
                "progressed": progressed,
                "predicted_delta_updrs": predicted["full"],
                "predicted_delta_updrs_clinical_only": predicted["clinical"],
                "progression_score_fixed": fixed_score,
                "progression_score_strict": strict_score,
                "clinical_probability": clinical_probability}))

    # ---- result tables -----------------------------------------------------
    def _selection_table(self, catalog, biomarkers, chosen, importance_sum,
                         n) -> pd.DataFrame:
        """How often each biomarker was in a fold's top 10. Ties are broken
        by mean |SHAP|. The panel is the top of this table."""
        table = pd.DataFrame({
            "feature": biomarkers,
            "selection_pct": [100 * chosen[c] / n for c in biomarkers],
            "mean_abs_shap": [importance_sum[c] / n for c in biomarkers]})
        table = table.sort_values(["selection_pct", "mean_abs_shap"],
                                  ascending=False).reset_index(drop=True)
        table["label"] = [catalog.label(c) for c in table.feature]
        table["modality"] = [catalog.modality(c) for c in table.feature]
        table["in_panel"] = table.index < self.config.panel_size
        return table

    def _panel_table(self, catalog, selection, model, X, fold_cutoffs) -> pd.DataFrame:
        """The fixed panel: cut-off on all patients, and its spread over folds."""
        panel = model.biomarkers
        points = model.points(X)
        return pd.DataFrame({
            "rank": range(1, len(panel) + 1),
            "label": [catalog.label(c) for c in panel],
            "modality": [catalog.modality(c) for c in panel],
            "feature": panel,
            "selection_pct": list(selection.selection_pct[:len(panel)]),
            "scores_a_point_when": [model.rule(c) for c in panel],
            "cutoff": [model.cutoff[c] for c in panel],
            "fold_cutoff_median": [float(np.median(fold_cutoffs[c])) for c in panel],
            "fold_cutoff_q1": [float(np.percentile(fold_cutoffs[c], 25)) for c in panel],
            "fold_cutoff_q3": [float(np.percentile(fold_cutoffs[c], 75)) for c in panel],
            "pct_patients_scoring": 100 * points.mean(axis=0),
        })

    def _prediction_table(self, delta, predicted) -> pd.DataFrame:
        pearson = lambda a, b: stats.pearsonr(a, b)[0]          # noqa: E731
        rows = []
        for key, name in (("full", PREDICTION_MODEL),
                          ("clinical", "Clinical variables only")):
            p = predicted[key]
            r2_lo, r2_hi = self.bootstrap.interval(r2_score, delta, p)
            r_lo, r_hi = self.bootstrap.interval(pearson, delta, p)
            rows.append({"model": name, "key": key, "n": len(delta),
                         "R2": r2_score(delta, p), "R2_lo": r2_lo, "R2_hi": r2_hi,
                         "r": pearson(delta, p), "r_lo": r_lo, "r_hi": r_hi,
                         "spearman": stats.spearmanr(delta, p)[0],
                         "RMSE": float(np.sqrt(np.mean((delta - p) ** 2))),
                         "MAE": float(np.mean(np.abs(delta - p)))})
        return pd.DataFrame(rows)

    def _classification_table(self, progressed, scores: Dict[str, np.ndarray]) -> pd.DataFrame:
        rows = []
        for key, name, validation in (
                ("fixed", PROGRESSION_MODEL, "fixed panel"),
                ("strict", PROGRESSION_MODEL, "strict (panel chosen per fold)"),
                ("clinical", CLINICAL_MODEL, "leave-one-out")):
            lo, hi = self.bootstrap.interval(roc_auc_score, progressed, scores[key])
            row = {"model": name, "key": key, "validation": validation,
                   "n": len(progressed), "AUC": roc_auc_score(progressed, scores[key]),
                   "AUC_lo": lo, "AUC_hi": hi}
            if key != "clinical":
                d_lo, d_hi, p = self.bootstrap.auc_difference(
                    progressed, scores[key], scores["clinical"])
                row.update(diff_vs_clinical=row["AUC"] - roc_auc_score(
                    progressed, scores["clinical"]), diff_vs_clinical_lo=d_lo,
                    diff_vs_clinical_hi=d_hi, p_not_better_than_clinical=p)
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _operating_points(progressed, fixed_score, panel_size) -> pd.DataFrame:
        """Sensitivity and specificity at every points threshold (0 to 10)."""
        points = fixed_score * panel_size
        positives, negatives = max(1, progressed.sum()), max(1, (progressed == 0).sum())
        table = pd.DataFrame([{
            "min_points": k,
            "sensitivity": float(((points >= k) & (progressed == 1)).sum() / positives),
            "specificity": float(((points < k) & (progressed == 0)).sum() / negatives),
            "n_flagged": int((points >= k).sum())} for k in range(panel_size + 1)])
        table["youden_J"] = table.sensitivity + table.specificity - 1
        return table
