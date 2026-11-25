"""
Figure 1. Change in every digital biomarker from 2020 to 2025, by group.

One volcano plot per group: effect size (x) against FDR-adjusted
significance (y). Significant biomarkers are named in the side margins,
coloured by modality, with a line to their point.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..analysis.columns import readable_name
from ..config import GROUPS
from .base import StudyFigure


class LongitudinalChangeFigure(StudyFigure):
    number = 1
    filename = "Figure1_longitudinal_change"
    height_inches = 10.0

    @property
    def title(self) -> str:
        return ("Longitudinal changes in digital biomarkers between 2020 and "
                "2025, by progression group")

    def draw(self, figure: Figure) -> None:
        table = self.results.longitudinal_change.copy()
        table["significance"] = -np.log10(table["adjusted_p_value"].clip(lower=1e-16))
        x, y = table["effect_size"], table["significance"]
        pad = 1.05 * (x.max() - x.min())          # room for names on each side
        xlim = (x.min() - pad, x.max() + pad)
        ylim = (-0.10 * y.max(), 1.10 * y.max())

        grid = figure.add_gridspec(3, 1, left=0.11, right=0.97, top=0.90,
                                   bottom=0.06, hspace=0.62)
        for row, (group, letter) in enumerate(zip(GROUPS, "ABC")):
            ax = figure.add_subplot(grid[row])
            rows = table[table.group == group]
            n_sig = int((rows.adjusted_p_value < self.config.alpha).sum())
            self.draw_volcano(ax, rows, group, xlim, ylim)
            self.heading(ax, letter, self.group_label(group),
                         f"n = {int(rows.n.iloc[0])};  {n_sig} of {len(rows)} "
                         f"biomarkers changed significantly (FDR < 0.05)")

    def draw_volcano(self, ax: Axes, rows: pd.DataFrame, group: str,
                     xlim, ylim) -> None:
        s = self.style
        significant = rows.adjusted_p_value < self.config.alpha
        ax.scatter(rows.effect_size, rows.significance, s=s.marker_size,
                   c=np.where(significant, s.group_colors[group], "#BBBBBB"),
                   edgecolors="white", linewidths=0.6, zorder=3)
        ax.axvline(0, color="black", linewidth=0.8, alpha=0.45)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Standardized effect size (Cohen's d or rank-biserial r)")
        ax.set_ylabel("−log10(FDR-adjusted p)")
        left_edge, right_edge = self.label_columns(ax, rows[significant], xlim, ylim)
        # FDR threshold, drawn only between the two name columns
        ax.plot([left_edge, right_edge], [-np.log10(self.config.alpha)] * 2,
                color="black", linestyle="--", linewidth=1.0, alpha=0.8)

    def label_columns(self, ax: Axes, rows: pd.DataFrame, xlim, ylim):
        """Name each significant biomarker in the left (negative effect) or
        right (positive effect) margin, ordered by significance, and draw a
        line from the name to its point. Returns the inner edges of the two
        name columns."""
        s = self.style
        gutter = 0.012 * (xlim[1] - xlim[0])
        span = ylim[1] - ylim[0]
        placed = {"left": [], "right": []}
        for side in ("left", "right"):
            on_side = rows[(rows.effect_size < 0) if side == "left"
                           else (rows.effect_size >= 0)]
            on_side = on_side.sort_values("significance", ascending=False)
            heights = np.linspace(ylim[1] - 0.05 * span, ylim[0] + 0.05 * span,
                                  max(len(on_side), 1))
            for height, (_, r) in zip(heights, on_side.iterrows()):
                text = ax.text(xlim[0] + gutter if side == "left" else xlim[1] - gutter,
                               height, readable_name(r.feature),
                               fontsize=s.small_label_size,
                               ha="left" if side == "left" else "right",
                               va="center", color=s.modality_colors[r.modality],
                               fontweight="bold" if r.modality == "gait" else "normal")
                placed[side].append((text, r.effect_size, r.significance))

        # Right-align the left column and left-align the right one, so every
        # line ends on a common edge and never crosses a neighbouring name.
        figure = ax.figure
        renderer = figure.canvas.get_renderer()
        to_data = ax.transData.inverted()

        def width(text):
            box = text.get_window_extent(renderer)
            return to_data.transform((box.x1, 0))[0] - to_data.transform((box.x0, 0))[0]

        edges = {"left": xlim[0] + gutter, "right": xlim[1] - gutter}
        for side, items in placed.items():
            if not items:
                continue
            widest = max(width(t) for t, _, _ in items)
            edge = (xlim[0] + gutter + widest if side == "left"
                    else xlim[1] - gutter - widest)
            edges[side] = edge
            for text, px, py in items:
                text.set_x(edge)
                text.set_ha("right" if side == "left" else "left")
                end = edge + (gutter / 3 if side == "left" else -gutter / 3)
                ax.plot([end, px], [text.get_position()[1], py],
                        color="#9A9A9A", linewidth=0.5, zorder=2)
        return edges["left"] + gutter, edges["right"] - gutter
