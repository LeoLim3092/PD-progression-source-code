"""
The analysis from raw data to result tables, and the object that loads
those results back for the figures and the report.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..config import StudyConfig
from ..tools.console import Console
from ..tools.paths import ProjectPaths
from .cohort import CompleteCaseSelector
from .data_preparation import StudyDatasetBuilder
from .evaluation import LeaveOneOutStudy, ModelResults
from .statistics import GroupComparison, LongitudinalChange, remove_iqr_outliers


@dataclass
class StudyResults:
    """Everything the analysis produced, as tables."""

    cohort: pd.DataFrame                 # patient-level
    exclusions: pd.DataFrame
    longitudinal_change: pd.DataFrame
    gait_comparison: pd.DataFrame
    models: ModelResults

    @classmethod
    def load(cls, paths: ProjectPaths) -> "StudyResults":
        return cls(
            cohort=pd.read_csv(paths.cohort_file),
            exclusions=pd.read_csv(paths.tables_dir / "cohort_exclusions.csv"),
            longitudinal_change=pd.read_csv(paths.tables_dir / "longitudinal_change.csv"),
            gait_comparison=pd.read_csv(paths.tables_dir / "gait_group_comparison.csv"),
            models=ModelResults.load(paths.tables_dir, paths.patient_data_dir),
        )


class AnalysisPipeline:
    """Part 1 of the study: data preparation, cohort, statistics, models."""

    def __init__(self, config: StudyConfig, paths: ProjectPaths, console: Console):
        self.config = config
        self.paths = paths
        self.console = console

    def run(self) -> StudyResults:
        self.paths.create_output_folders()

        with self.console.step("Data preparation"):
            dataset = StudyDatasetBuilder(self.paths.dataset_dir,
                                          self.paths.corrected_angles_file,
                                          self.console).build()
            dataset.to_csv(self.paths.dataset_file, index=False)

        with self.console.step("Analysis cohort (complete case)"):
            cohort = CompleteCaseSelector(self.config, self.console).select(dataset)
            cohort.data.to_csv(self.paths.cohort_file, index=False)
            cohort.exclusions.to_csv(self.paths.tables_dir / "cohort_exclusions.csv",
                                     index=False)

        with self.console.step("Change 2020 to 2025 within each group (Figure 1)"):
            longitudinal = LongitudinalChange(self.config.alpha).run(cohort.data)
            longitudinal.to_csv(self.paths.tables_dir / "longitudinal_change.csv",
                                index=False)

        with self.console.step("Gait measures across groups (Figure 2)"):
            gait = self.gait_comparisons(cohort.data)
            gait_table = pd.DataFrame([row for result in gait.values()
                                       for row in result.to_rows()])
            gait_table.to_csv(self.paths.tables_dir / "gait_group_comparison.csv",
                              index=False)

        with self.console.step("Leave-one-out models (Figure 4)"):
            models = LeaveOneOutStudy(self.config, self.console).run(cohort.data)
            models.save(self.paths.tables_dir, self.paths.patient_data_dir)

        return StudyResults(cohort.data, cohort.exclusions, longitudinal,
                            gait_table, models)

    def gait_comparisons(self, cohort: pd.DataFrame):
        """Figure 2's tests, after removing outliers (1.5 x IQR, per visit)."""
        features = list(self.config.figure2_gait_features)
        cleaned = remove_iqr_outliers(cohort, features)
        comparison = GroupComparison(self.config.alpha)
        return {base: comparison.run(cleaned, base) for base in features}
