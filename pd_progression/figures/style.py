"""
The look of every figure: fonts, sizes, colours and output formats.

To restyle all figures, change a value here or pass your own FigureStyle:

    style = FigureStyle(font_family="Helvetica", tick_size=9)
    FigureMaker(results, config, style).save_all(folder)

Sizes are in points at the printed size (figures are 7.2 inches wide, the
text width of an A4 page), so 8 pt on screen is 8 pt on paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import matplotlib.pyplot as plt


@dataclass
class FigureStyle:
    # text
    font_family: str = "Arial"
    figure_title_size: float = 11
    panel_title_size: float = 9.5
    caption_size: float = 8
    label_size: float = 8.5
    tick_size: float = 8
    legend_size: float = 7.5
    annotation_size: float = 7.5
    small_label_size: float = 6         # biomarker names in Figure 1

    # lines and points
    line_width: float = 1.2
    marker_size: float = 22

    # colours
    ink: str = "#1A1A1A"
    muted: str = "#5A5A5A"
    grid_grey: str = "#909090"
    group_colors: Dict[str, str] = field(default_factory=lambda: {
        "Non-progress": "#2CA02C",      # Early Stable
        "Progression": "#FF4500",       # Early Progressed
        "Advanced PD": "#8B0000",       # Advanced PD
    })
    modality_colors: Dict[str, str] = field(default_factory=lambda: {
        "gait": "#FF8C00", "hand": "#00008B", "speech": "#008080",
        "other": "#808080"})
    progression_model_color: str = "#FF4500"
    clinical_model_color: str = "#2CA02C"
    below_threshold_color: str = "#4C78A8"
    above_threshold_color: str = "#FF4500"

    # output
    show_figure_title: bool = True
    dpi: int = 300
    formats: Tuple[str, ...] = ("png", "svg", "pdf")

    def apply(self) -> None:
        """Set matplotlib's defaults to this style."""
        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": [self.font_family, "DejaVu Sans"],
            "font.size": self.tick_size,
            "text.color": self.ink,
            "axes.labelsize": self.label_size,
            "axes.labelcolor": self.ink,
            "axes.edgecolor": "#404040",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": self.tick_size,
            "ytick.labelsize": self.tick_size,
            "xtick.color": "#404040",
            "ytick.color": "#404040",
            "xtick.labelcolor": self.ink,
            "ytick.labelcolor": self.ink,
            "legend.fontsize": self.legend_size,
            "legend.frameon": False,
            "lines.linewidth": self.line_width,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            # keep text as text in SVG and PDF, so it stays editable
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        })
