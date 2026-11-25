"""
What every figure has in common: building, panel headings, saving.

A figure subclass sets its number, title and size, and implements `draw`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..analysis.pipeline import StudyResults
from ..config import GROUP_NAMES, StudyConfig
from .style import FigureStyle

# Panel headings are placed in points above the top-left corner of the axes.
HEADING_X = 0.012            # figure fraction: every heading starts here


class StudyFigure(ABC):
    number: int = 0
    filename: str = ""
    width_inches: float = 7.2
    height_inches: float = 9.0

    def __init__(self, results: StudyResults, config: StudyConfig,
                 style: FigureStyle):
        self.results = results
        self.config = config
        self.style = style

    # ---- to implement --------------------------------------------------------
    @property
    @abstractmethod
    def title(self) -> str:
        """The figure title (without 'Figure N.')."""

    @abstractmethod
    def draw(self, figure: Figure) -> None:
        """Create the axes and draw every panel."""

    # ---- shared -----------------------------------------------------------
    def build(self) -> Figure:
        self.style.apply()
        figure = plt.figure(figsize=(self.width_inches, self.height_inches))
        self.draw(figure)
        if self.style.show_figure_title:
            figure.text(HEADING_X, 0.995, f"Figure {self.number}. {self.title}",
                        ha="left", va="top", wrap=True,
                        fontsize=self.style.figure_title_size,
                        fontweight="bold", color=self.style.ink)
        return figure

    def save(self, folder: Path) -> List[Path]:
        figure = self.build()
        written = []
        for fmt in self.style.formats:
            path = folder / f"{self.filename}.{fmt}"
            figure.savefig(path, dpi=self.style.dpi)
            written.append(path)
        plt.close(figure)
        return written

    def heading(self, ax: Axes, letter: str, title: str,
                subtitle: Optional[str] = None, gap: float = 6) -> None:
        """'A  Title' in bold above the panel, with an optional subtitle."""
        s = self.style
        lift = gap + (s.caption_size + 3 if subtitle else 0)
        ax.annotate(f"{letter}   {title}", xy=(HEADING_X, 1), textcoords="offset points",
                    xycoords=("figure fraction", "axes fraction"),
                    xytext=(0, lift), ha="left", va="bottom",
                    fontsize=s.panel_title_size, fontweight="bold", color=s.ink)
        if subtitle:
            ax.annotate(subtitle, xy=(HEADING_X, 1), textcoords="offset points",
                        xycoords=("figure fraction", "axes fraction"),
                        xytext=(0, gap), ha="left", va="bottom",
                        fontsize=s.caption_size, style="italic", color=s.muted)

    def footnote(self, ax: Axes, text: str, drop: float = 26) -> None:
        """A line of statistics below the panel."""
        ax.annotate(text, xy=(HEADING_X, 0), textcoords="offset points",
                    xycoords=("figure fraction", "axes fraction"),
                    xytext=(0, -drop), ha="left", va="top",
                    fontsize=self.style.caption_size, color=self.style.ink)

    @staticmethod
    def group_label(group: str) -> str:
        """'Non-progress' -> 'Early Stable'."""
        return GROUP_NAMES[group]

    @property
    def cohort_size(self) -> int:
        return len(self.results.cohort)
