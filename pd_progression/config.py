"""
Study settings shared by the analysis, the figures and the report.

Change a number here and every part of the pipeline follows it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

# The three clinical groups, defined by Hoehn & Yahr stage in 2020 and 2025.
# Keys are the values stored in the data; values are the names used in print.
GROUP_NAMES: Dict[str, str] = {
    "Non-progress": "Early Stable",
    "Progression": "Early Progressed",
    "Advanced PD": "Advanced PD",
}
GROUPS: Tuple[str, ...] = tuple(GROUP_NAMES)

# Column names used throughout.
SUBJECT_ID = "Subject number"
GROUP_COLUMN = "progression_group"
OUTCOME = "Delta_UPDRS"                     # UPDRS III, 2025 minus 2020

# Display names of the three models.
PREDICTION_MODEL = "ΔUPDRS III prediction model"
PROGRESSION_MODEL = "UPDRS progression model"
CLINICAL_MODEL = "Clinical model"


@dataclass(frozen=True)
class StudyConfig:
    """Every analysis choice in one place."""

    # Progression: worsening of at least this many UPDRS III points.
    progression_threshold: float = 5.0

    # The UPDRS progression model scores this many biomarkers.
    panel_size: int = 10

    # A biomarker cut-off may not flag fewer than this percentage of the
    # training patients, or more than 100 minus it.
    cutoff_percentile_floor: float = 20.0

    # Age at onset, sex and 2020 Hoehn & Yahr stage: always in the
    # prediction model, and the only inputs of the clinical model.
    clinical_covariates: Tuple[str, ...] = ("age_at_onset", "gender",
                                            "pd_stage_2020")

    # The three gait measures shown in Figure 2.
    figure2_gait_features: Tuple[str, ...] = (
        "average_foot_steps_per_round_mean",
        "Max Step Length",
        "turning_duration_gradient_slope_mean",
    )

    alpha: float = 0.05
    n_bootstrap: int = 4000
    random_seed: int = 42

    # LightGBM settings of the ΔUPDRS III prediction model (fixed in advance;
    # see output/METHODS.md for their provenance).
    prediction_model_params: Dict[str, float] = field(default_factory=lambda: dict(
        n_estimators=500, max_depth=2, learning_rate=0.03, num_leaves=31,
        min_child_samples=20, reg_lambda=20.0, subsample=0.8,
        colsample_bytree=1.0))

    @property
    def threshold_label(self) -> str:
        """'5' for 5.0, '4.5' for 4.5."""
        return f"{self.progression_threshold:g}"
