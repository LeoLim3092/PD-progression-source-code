"""
Figure 3. How progression is defined: a worsening of at least 5 points in
UPDRS III over five years.

  A  distribution of the five-year change, split at the threshold
  B  progressors and non-progressors within each clinical group
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..config import GROUP_COLUMN, GROUPS, OUTCOME
from .base import StudyFigure


class ProgressionDefinitionFigure(StudyFigure):
    number = 3
    filename = "Figure3_progression_definition"
    height_inches = 8.6

    @property
    def title(self) -> str:
        return (f"Definition of motor progression: an increase of ≥ "
                f"{self.config.threshold_label} points in MDS-UPDRS Part III "
                f"over five years")

    def draw(self, figure: Figure) -> None:
        delta = self.results.cohort[OUTCOME].to_numpy(dtype=float)
        threshold = self.config.progression_threshold
        below, above = int((delta < threshold).sum()), int((delta >= threshold).sum())

        grid = figure.add_gridspec(2, 1, left=0.17, right=0.83, top=0.89,
                                   bottom=0.09, hspace=0.55)
        ax_a, ax_b = figure.add_subplot(grid[0]), figure.add_subplot(grid[1])

        self.draw_histogram(ax_a, delta)
        self.heading(ax_a, "A", "Distribution of the five-year change in "
                     "MDS-UPDRS Part III",
                     f"{below} patients below {self.config.threshold_label} "
                     f"points, {above} at or above")

        share_stable = self.draw_group_bars(ax_b, delta)
        self.heading(ax_b, "B", "Progression status within each clinical group",
                     "UPDRS-defined progression compared with groups defined "
                     "by Hoehn & Yahr stage")
        self.footnote(ax_b, f"{share_stable:.0f}% of Early Stable patients "
                      f"worsened by ≥ {self.config.threshold_label} points, a "
                      f"change close to the measurement error of UPDRS III",
                      drop=38)

    def labels(self):
        t = self.config.threshold_label
        return f"ΔUPDRS < {t}", f"ΔUPDRS ≥ {t}"

    def draw_histogram(self, ax: Axes, delta: np.ndarray) -> None:
        s, threshold = self.style, self.config.progression_threshold
        low_label, high_label = self.labels()
        # 3-point bins with an edge on the threshold, so no bin straddles it
        bins = np.arange(np.floor((delta.min() - threshold) / 3) * 3 + threshold,
                         delta.max() + 3, 3)
        for part, color, label in ((delta[delta < threshold], s.below_threshold_color, low_label),
                                   (delta[delta >= threshold], s.above_threshold_color, high_label)):
            ax.hist(part, bins=bins, color=color, edgecolor="#404040",
                    linewidth=0.7, label=f"{label}  (n = {len(part)})")
        ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5)
        ax.set_xlabel("ΔUPDRS III  (2025 − 2020, points)")
        ax.set_ylabel("Number of patients")
        ax.legend(loc="upper right")

    def draw_group_bars(self, ax: Axes, delta: np.ndarray) -> float:
        """Returns the % of Early Stable patients at or above the threshold."""
        s, threshold = self.style, self.config.progression_threshold
        status = np.where(delta >= threshold, "above", "below")
        counts = pd.crosstab(self.results.cohort[GROUP_COLUMN], status).reindex(GROUPS)
        x, width = np.arange(len(GROUPS)), 0.38
        for offset, key, color, label in (
                (-width / 2, "below", s.below_threshold_color, self.labels()[0]),
                (width / 2, "above", s.above_threshold_color, self.labels()[1])):
            bars = ax.bar(x + offset, counts[key], width, color=color,
                          edgecolor="#404040", linewidth=0.8, label=label)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                        f"{int(bar.get_height())}", ha="center", va="bottom",
                        fontsize=s.annotation_size, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{self.group_label(g)}\n(n = {int(counts.loc[g].sum())})"
                            for g in GROUPS])
        ax.set_ylabel("Number of patients")
        ax.set_ylim(0, counts.values.max() * 1.45)
        ax.legend(loc="upper center", ncol=2)
        stable = counts.loc["Non-progress"]
        return 100 * stable["above"] / stable.sum()
