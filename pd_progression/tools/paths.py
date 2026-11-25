"""Where every input is read from and every output is written to."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Folder layout of one run.

    output/pd_progression/
        patient_data/   patient-level files: never commit or publish
        tables/         result tables (no patient rows)
        figures/        Figures 1-4 (PNG, SVG, PDF)
        report/         results summary
    """

    root: Path                                   # the repository folder
    output_dir: Path

    @classmethod
    def default(cls, root: Path, output_dir: Path | None = None) -> "ProjectPaths":
        return cls(root=root,
                   output_dir=output_dir or root / "output" / "pd_progression")

    # ---- inputs (read only) -----------------------------------------------
    @property
    def dataset_dir(self) -> Path:
        return self.root / "dataset"

    @property
    def corrected_angles_file(self) -> Path:
        """Corrected joint angles, made by src/process_3d_gait_angles.py from
        raw 3D pose files that are not in dataset/."""
        return self.root / "output" / "Gait_Angle_Corrected_Wide.csv"

    # ---- outputs ------------------------------------------------------------
    @property
    def patient_data_dir(self) -> Path:
        return self.output_dir / "patient_data"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def report_dir(self) -> Path:
        return self.output_dir / "report"

    @property
    def dataset_file(self) -> Path:
        return self.patient_data_dir / "dataset_all_patients.csv"

    @property
    def cohort_file(self) -> Path:
        return self.patient_data_dir / "analysis_cohort.csv"

    def create_output_folders(self) -> None:
        for folder in (self.patient_data_dir, self.tables_dir,
                       self.figures_dir, self.report_dir):
            folder.mkdir(parents=True, exist_ok=True)
