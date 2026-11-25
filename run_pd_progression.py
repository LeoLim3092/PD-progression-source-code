"""
Run the PD progression study.

    py src/run_pd_progression.py               # analysis, figures and report
    py src/run_pd_progression.py analysis      # part 1 only
    py src/run_pd_progression.py figures       # part 2, from saved results
    py src/run_pd_progression.py report        # part 3, from saved results

Options
    --out <folder>        output folder (default output/pd_progression)
    --threshold <points>  ΔUPDRS III defining progression (default 5)
    --formats png svg pdf figure file formats
    --quiet               fewer messages

Outputs (see pd_progression/tools/paths.py)
    patient_data/   patient-level files: never commit or publish
    tables/         result tables
    figures/        Figures 1-4
    report/         results_summary.md
"""
from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

from pd_progression.analysis import AnalysisPipeline, StudyResults  # noqa: E402
from pd_progression.config import StudyConfig                        # noqa: E402
from pd_progression.figures import FigureMaker, FigureStyle          # noqa: E402
from pd_progression.tools.console import Console                     # noqa: E402
from pd_progression.tools.paths import ProjectPaths                  # noqa: E402
from pd_progression.tools.report import ResultsReport                # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("part", nargs="?", default="all",
                        choices=["all", "analysis", "figures", "report"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--formats", nargs="+", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = StudyConfig()
    if args.threshold is not None:
        config = replace(config, progression_threshold=args.threshold)
    paths = ProjectPaths.default(HERE.parent, args.out)
    paths.create_output_folders()
    console = Console(quiet=args.quiet)
    style = FigureStyle()
    if args.formats:
        style.formats = tuple(args.formats)

    if args.part in ("all", "analysis"):
        results = AnalysisPipeline(config, paths, console).run()
    else:
        results = StudyResults.load(paths)

    figures = []
    if args.part in ("all", "figures"):
        with console.step("Figures"):
            figures = FigureMaker(results, config, style).save_all(paths.figures_dir)
            console.info(f"{len(figures)} files in {paths.figures_dir}")
    else:
        figures = sorted(paths.figures_dir.glob("*.png"))

    if args.part in ("all", "report"):
        with console.step("Results summary"):
            report = ResultsReport(results, config).write(
                paths.report_dir / "results_summary.md", figures)
            console.info(str(report))


if __name__ == "__main__":
    main()
