"""
Figure 2. The three gait measures whose five-year change differed between
groups: 2020 and 2025 values for each group, outliers removed.

Brackets mark significant tests:
  black, over each group      2020 vs 2025 (paired t-test)
  grey, between groups        Welch t-test at that visit, after a
                              significant ANOVA
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ..analysis.columns import readable_name
from ..analysis.statistics import (GroupComparison, format_p,
                                   remove_iqr_outliers, significance_stars)
from ..config import GROUP_COLUMN, GROUPS
from .base import StudyFigure

GROUP_SPACING = 2.6        # x distance between group clusters
VISIT_OFFSET = 0.95        # x distance between a group's 2020 and 2025 boxes


class GaitGroupsFigure(StudyFigure):
    number = 2
    filename = "Figure2_gait_measures_by_group"
    height_inches = 9.6

    @property
    def title(self) -> str:
        return (f"Between-group differences in the five-year change of gait "
                f"parameters (n = {self.cohort_size})")

    def draw(self, figure: Figure) -> None:
        features = list(self.config.figure2_gait_features)
        cleaned = remove_iqr_outliers(self.results.cohort, features)
        comparison = GroupComparison(self.config.alpha)

        grid = figure.add_gridspec(3, 1, left=0.10, right=0.97, top=0.90,
                                   bottom=0.07, hspace=0.75)
        for row, (feature, letter) in enumerate(zip(features, "ABC")):
            ax = figure.add_subplot(grid[row])
            result = comparison.run(cleaned, feature)
            self.draw_boxes(ax, cleaned, feature, result)
            self.heading(ax, letter, self.panel_title(feature),
                         "2020 and 2025 values by group; outliers "
                         "(1.5 × IQR, per visit) removed")
            self.footnote(ax, self.statistics_line(result), drop=20)

    @staticmethod
    def panel_title(feature: str) -> str:
        return {"average_foot_steps_per_round_mean": "Number of steps per round"
                }.get(feature, readable_name(feature))

    @staticmethod
    def statistics_line(result) -> str:
        def part(p):
            return f"{format_p(p)} ({significance_stars(p)})"
        return (f"Between groups, 2020: {part(result.between_groups_p['2020'])}   |   "
                f"2025: {part(result.between_groups_p['2025'])}   |   "
                f"Group × time (rate of change): {part(result.rate_of_change_p)}, "
                f"uncorrected")

    def draw_boxes(self, ax: Axes, data: pd.DataFrame, feature: str, result) -> None:
        s = self.style
        rng = np.random.default_rng(self.config.random_seed)
        positions, values, colors, alphas = [], [], [], []
        for g_index, group in enumerate(GROUPS):
            rows = data[data[GROUP_COLUMN] == group]
            for v_index, visit in enumerate(("2020", "2025")):
                positions.append(g_index * GROUP_SPACING + v_index * VISIT_OFFSET)
                values.append(rows[f"{feature}_{visit}"].dropna().to_numpy())
                colors.append(s.group_colors[group])
                alphas.append(0.35 if visit == "2020" else 0.90)

        boxes = ax.boxplot(values, positions=positions, widths=0.80,
                           showfliers=False, patch_artist=True, showmeans=True,
                           meanline=True, medianprops={"linewidth": 0},
                           meanprops={"color": "black", "linewidth": 1.4},
                           whiskerprops={"color": "#404040", "linewidth": 0.9},
                           capprops={"color": "#404040", "linewidth": 0.9})
        for box, color, alpha in zip(boxes["boxes"], colors, alphas):
            box.set(facecolor=color, alpha=alpha, edgecolor="#404040", linewidth=0.9)
        for x, v, color in zip(positions, values, colors):
            ax.scatter(x + rng.uniform(-0.17, 0.17, len(v)), v, s=8, color=color,
                       alpha=0.85, edgecolors="black", linewidths=0.3, zorder=3)

        low, high = self.draw_brackets(ax, values, result)
        ax.set_ylim(low, high)
        ax.set_xticks([g * GROUP_SPACING + VISIT_OFFSET / 2 for g in range(3)])
        ax.set_xticklabels([self.group_label(g) for g in GROUPS])
        ax.set_ylabel("Measured value")
        ax.legend(handles=[Patch(facecolor="#808080", alpha=0.35,
                                 edgecolor="#404040", label="2020"),
                           Patch(facecolor="#808080", alpha=0.90,
                                 edgecolor="#404040", label="2025")],
                  loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)

    def draw_brackets(self, ax: Axes, values, result):
        """Significance brackets above the boxes. Returns the y-range needed."""
        s = self.style
        every = np.concatenate([v for v in values if len(v)])
        top, bottom = np.nanmax(every), np.nanmin(every)
        span = (top - bottom) or 1.0
        tick = span * 0.022

        def bracket(x0, x1, y, label, color):
            ax.plot([x0, x0, x1, x1], [y, y + tick, y + tick, y], color=color,
                    linewidth=0.9)
            ax.text((x0 + x1) / 2, y + tick, label, ha="center", va="bottom",
                    fontsize=s.annotation_size, fontweight="bold", color=color)

        for g_index, group in enumerate(GROUPS):          # 2020 vs 2025
            p = result.paired_p[group]
            if not pd.isna(p):
                x0 = g_index * GROUP_SPACING
                bracket(x0, x0 + VISIT_OFFSET, top + span * 0.07,
                        significance_stars(p), "black")
        level = 1                                          # between groups
        for visit, offset, color in (("2025", VISIT_OFFSET, "#404040"),
                                     ("2020", 0.0, "#909090")):
            pairs = [(pair, p) for pair, p in result.pairwise_p[visit].items()
                     if p < self.config.alpha]
            pairs.sort(key=lambda kv: abs(GROUPS.index(kv[0][1]) - GROUPS.index(kv[0][0])))
            for (a, b), p in pairs:
                bracket(GROUPS.index(a) * GROUP_SPACING + offset,
                        GROUPS.index(b) * GROUP_SPACING + offset,
                        top + span * (0.17 + 0.13 * level),
                        f"{significance_stars(p)} ({visit})", color)
                level += 1
        return bottom - span * 0.09, top + span * (0.26 + 0.13 * max(level, 1))

