"""
Part 2: the publication figures, each one a single matplotlib figure.

    style.py                              fonts, sizes, colours, formats
    base.py                               what every figure shares
    figure1_longitudinal_change.py        Figure 1
    figure2_gait_groups.py                Figure 2
    figure3_progression_definition.py     Figure 3
    figure4_models.py                     Figure 4

Every figure is saved as PNG, SVG and PDF; text stays editable in SVG/PDF.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from ..analysis.pipeline import StudyResults
from ..config import StudyConfig
from .figure1_longitudinal_change import LongitudinalChangeFigure
from .figure2_gait_groups import GaitGroupsFigure
from .figure3_progression_definition import ProgressionDefinitionFigure
from .figure4_models import ModelsFigure
from .style import FigureStyle

ALL_FIGURES = [LongitudinalChangeFigure, GaitGroupsFigure,
               ProgressionDefinitionFigure, ModelsFigure]


class FigureMaker:
    """Draws and saves every figure from one set of results."""

    def __init__(self, results: StudyResults, config: StudyConfig,
                 style: FigureStyle | None = None):
        self.results = results
        self.config = config
        self.style = style or FigureStyle()

    def save_all(self, folder: Path) -> List[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        written = []
        for figure_class in ALL_FIGURES:
            written += figure_class(self.results, self.config, self.style).save(folder)
        return written
