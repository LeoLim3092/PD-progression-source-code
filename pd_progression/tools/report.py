"""Writes the results summary: the key numbers of one run, in Markdown."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import List

from ..analysis.pipeline import StudyResults
from ..config import GROUP_NAMES, StudyConfig


class ResultsReport:
    def __init__(self, results: StudyResults, config: StudyConfig):
        self.results = results
        self.config = config

    def write(self, path: Path, figures: List[Path] | None = None) -> Path:
        path.write_text("\n".join(self.lines(figures or [])), encoding="utf-8")
        return path

    @staticmethod
    def _ci(value: float, low: float, high: float, digits: int = 2) -> str:
        return f"{value:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"

    def lines(self, figures: List[Path]) -> List[str]:
        r, c = self.results, self.config
        cohort = r.cohort
        groups = cohort.progression_group.value_counts()
        progressed = int((cohort.Delta_UPDRS >= c.progression_threshold).sum())
        prediction = r.models.prediction_performance.set_index("key")
        classification = r.models.classification_performance.set_index("key")

        out = [f"# PD progression study: results summary ({date.today()})", "",
               "## Cohort", "",
               "Complete case: patients missing any analysis value are "
               "excluded; nothing is imputed.", "",
               "| Reason | Patients |", "|---|---|"]
        out += [f"| {row.reason} | {row.patients} |"
                for row in r.exclusions.itertuples()]
        out += ["", "| Group | n |", "|---|---|"]
        out += [f"| {name} | {int(groups.get(key, 0))} |"
                for key, name in GROUP_NAMES.items()]
        out += [f"| ΔUPDRS III ≥ {c.threshold_label} (progressed) | {progressed} |",
                "", "## ΔUPDRS III prediction model (leave-one-out)", "",
                "| Inputs | R² (95% CI) | r (95% CI) | RMSE |", "|---|---|---|---|"]
        for key in prediction.index:
            p = prediction.loc[key]
            out.append(f"| {p.model} | {self._ci(p.R2, p.R2_lo, p.R2_hi)} | "
                       f"{self._ci(p.r, p.r_lo, p.r_hi)} | {p.RMSE:.1f} |")
        out += ["", f"## Identifying progression (ΔUPDRS III ≥ {c.threshold_label})",
                "", "| Model | Validation | AUC (95% CI) | vs clinical model |",
                "|---|---|---|---|"]
        for key in classification.index:
            m = classification.loc[key]
            diff = (f"{m.diff_vs_clinical:+.2f} ({m.diff_vs_clinical_lo:+.2f} to "
                    f"{m.diff_vs_clinical_hi:+.2f})"
                    if key != "clinical" else "—")
            out.append(f"| {m.model} | {m.validation} | "
                       f"{self._ci(m.AUC, m.AUC_lo, m.AUC_hi)} | {diff} |")
        out += ["", "## The 10-biomarker panel", "",
                "| # | Biomarker | Modality | Selected | Scores a point when | "
                "Patients scoring |", "|---|---|---|---|---|---|"]
        for p in r.models.panel.itertuples():
            out.append(f"| {p.rank} | {p.label} | {p.modality} | "
                       f"{p.selection_pct:.0f}% | {p.scores_a_point_when} | "
                       f"{p.pct_patients_scoring:.0f}% |")
        if figures:
            out += ["", "## Figures", ""]
            out += [f"- `{f.name}`" for f in figures if f.suffix == ".png"]
        return out
