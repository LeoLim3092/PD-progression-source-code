"""
The analysis cohort: patients with every value the analysis uses.

Nothing is imputed. A patient is kept only if all of these are recorded:
  - UPDRS III at 2020 and 2025 (the outcome)
  - age at onset, sex and 2020 Hoehn & Yahr stage (the clinical model)
  - every digital biomarker at 2020 and 2025, and so its five-year change
Columns the analysis does not use (MoCA, MMSE, ...) never exclude anyone.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from ..config import GROUP_COLUMN, GROUP_NAMES, GROUPS, OUTCOME, StudyConfig
from ..tools.console import Console
from .columns import BiomarkerCatalog


@dataclass
class Cohort:
    """The complete-case patients, and a record of who was excluded."""

    data: pd.DataFrame
    exclusions: pd.DataFrame

    @property
    def size(self) -> int:
        return len(self.data)

    def group_sizes(self) -> Dict[str, int]:
        counts = self.data[GROUP_COLUMN].value_counts()
        return {g: int(counts.get(g, 0)) for g in GROUPS}


class CompleteCaseSelector:
    """Selects the patients with no missing analysis value."""

    def __init__(self, config: StudyConfig, console: Console):
        self.config = config
        self.console = console

    def required_columns(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        catalog = BiomarkerCatalog(data.columns)
        bases = catalog.bases()
        return {
            "outcome (UPDRS III)": ["updrs_iii_2020", "updrs_iii_2025", OUTCOME],
            "clinical (age, sex, H&Y)": list(self.config.clinical_covariates),
            "biomarker, 2020": [f"{b}_2020" for b in bases],
            "biomarker, 2025": [f"{b}_2025" for b in bases],
            "biomarker change": catalog.changes(),
        }

    def select(self, dataset: pd.DataFrame) -> Cohort:
        data = dataset[dataset[GROUP_COLUMN].isin(GROUPS)].reset_index(drop=True)
        required = self.required_columns(data)
        every_column = sorted({c for cols in required.values() for c in cols})

        rows = [{"reason": f"missing {name}",
                 "patients": int(data[cols].isna().any(axis=1).sum())}
                for name, cols in required.items()]
        complete = data[every_column].notna().all(axis=1)
        rows += [{"reason": "excluded (any of the above)",
                  "patients": int((~complete).sum())},
                 {"reason": "analysis cohort", "patients": int(complete.sum())}]

        cohort = Cohort(data[complete].reset_index(drop=True), pd.DataFrame(rows))
        sizes = ", ".join(f"{GROUP_NAMES[g]} {n}"
                          for g, n in cohort.group_sizes().items())
        self.console.info(f"cohort: {len(data)} patients in the three groups, "
                          f"{int((~complete).sum())} excluded for a missing "
                          f"value -> n = {cohort.size} ({sizes})")
        return cohort
