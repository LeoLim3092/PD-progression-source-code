"""
Figure 4. The ΔUPDRS III prediction model and the UPDRS progression model.

  A  predicted vs observed ΔUPDRS III (leave-one-out)
  B  ROC curves: UPDRS progression model vs clinical model
  C  how often each biomarker was selected, and the cut-off at which each
     panel biomarker scores a point
"""
from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve

from ..config import CLINICAL_MODEL, GROUPS, PREDICTION_MODEL, PROGRESSION_MODEL
from .base import StudyFigure

NUMBER_WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
                6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
ROWS_SHOWN = 14            # panel C shows the 14 most often selected


class ModelsFigure(StudyFigure):
    number = 4
    filename = "Figure4_prediction_and_progression_models"
    height_inches = 9.4

    @property
    def title(self) -> str:
        return (f"{PREDICTION_MODEL} and {PROGRESSION_MODEL}: estimation and "
                f"identification of five-year motor progression from digital "
                f"biomarkers (n = {self.cohort_size})")

    def draw(self, figure: Figure) -> None:
        top = figure.add_gridspec(1, 2, left=0.09, right=0.97, top=0.84,
                                  bottom=0.53, wspace=0.35)
        bottom = figure.add_gridspec(1, 1, left=0.30, right=0.80, top=0.40,
                                     bottom=0.06)
        ax_a, ax_b = figure.add_subplot(top[0]), figure.add_subplot(top[1])
        ax_c = figure.add_subplot(bottom[0])

        self.draw_prediction(ax_a)
        # same height as panel B's title, which has a two-line subtitle
        self.heading(ax_a, "A", "Predicted versus observed ΔUPDRS III",
                     gap=2 * self.style.caption_size + 12)
        self.draw_roc(ax_b)
        self.heading_right(ax_b, "B", f"Discrimination of ΔUPDRS III ≥ "
                           f"{self.config.threshold_label}",
                           f"{PROGRESSION_MODEL} versus clinical model (age, sex,\n"
                           f"baseline H&Y); leave-one-out, n = {self.cohort_size}")
        self.draw_selection(ax_c)
        self.heading(ax_c, "C", f"Selection frequency and scoring cut-offs of the "
                     f"{PROGRESSION_MODEL} biomarkers", self.panel_description())

    def heading_right(self, ax: Axes, letter: str, title: str, subtitle: str) -> None:
        """Heading for a panel in the right-hand column, aligned to its axes."""
        s = self.style
        ax.annotate(f"{letter}   {title}", xy=(-0.18, 1), xycoords="axes fraction",
                    xytext=(0, 2 * s.caption_size + 12), textcoords="offset points",
                    ha="left", va="bottom", fontsize=s.panel_title_size,
                    fontweight="bold", color=s.ink)
        ax.annotate(subtitle, xy=(-0.18, 1), xycoords="axes fraction",
                    xytext=(0, 6), textcoords="offset points", ha="left",
                    va="bottom", fontsize=s.caption_size, style="italic",
                    color=s.muted)

    def panel_description(self) -> str:
        panel = self.results.models.panel
        counts = {m: int((panel.modality == m).sum()) for m in ("gait", "hand", "speech")}
        return (f"{NUMBER_WORDS[counts['gait']].capitalize()} gait, "
                f"{NUMBER_WORDS[counts['hand']]} hand and "
                f"{NUMBER_WORDS[counts['speech']]} speech biomarkers; one point "
                f"per biomarker beyond its cut-off (native units), total score "
                f"0–{len(panel)}")

    # ---- panel A ------------------------------------------------------------
    def draw_prediction(self, ax: Axes) -> None:
        s = self.style
        scores = self.results.models.patient_scores
        observed, predicted = scores.observed_delta_updrs, scores.predicted_delta_updrs
        for group in GROUPS:
            rows = scores.group == group
            ax.scatter(observed[rows], predicted[rows], s=s.marker_size,
                       color=s.group_colors[group], alpha=0.85, edgecolors="black",
                       linewidths=0.4, label=self.group_label(group), zorder=3)
        low = min(observed.min(), predicted.min()) - 3
        high = max(observed.max(), predicted.max()) + 3
        ax.plot([low, high], [low, high], "k--", linewidth=1.1, alpha=0.75,
                label="Line of identity")
        slope, intercept = np.polyfit(observed, predicted, 1)
        ax.plot([low, high], [intercept + slope * low, intercept + slope * high],
                color="#404040", linewidth=1.1, label="Regression line")
        ax.axvline(self.config.progression_threshold, color="#909090",
                   linewidth=0.8, linestyle=":")
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Observed ΔUPDRS III (points)")
        ax.set_ylabel("Predicted ΔUPDRS III (points)")
        ax.legend(loc="upper left", fontsize=s.legend_size - 1)

    # ---- panel B ------------------------------------------------------------
    def draw_roc(self, ax: Axes) -> None:
        s = self.style
        scores = self.results.models.patient_scores
        performance = self.results.models.classification_performance.set_index("key")
        for column, key, name, color, width in (
                ("progression_score_fixed", "fixed", PROGRESSION_MODEL,
                 s.progression_model_color, 2.0),
                ("clinical_probability", "clinical", CLINICAL_MODEL,
                 s.clinical_model_color, 1.5)):
            fpr, tpr, _ = roc_curve(scores.progressed, scores[column])
            ax.plot(fpr, tpr, color=color, linewidth=width,
                    label=f"{name} (AUC {performance.loc[key, 'AUC']:.2f})")
        ax.plot([0, 1], [0, 1], color="#909090", linewidth=0.8, label="Chance")
        best = self.results.models.operating_points
        best = best.loc[best.youden_J.idxmax()]
        ax.scatter([1 - best.specificity], [best.sensitivity], s=40,
                   color=s.progression_model_color, edgecolors="black",
                   linewidths=0.8, zorder=5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("1 − specificity")
        ax.set_ylabel("Sensitivity")
        ax.legend(loc="lower right", fontsize=s.legend_size - 1)

    # ---- panel C ------------------------------------------------------------
    def draw_selection(self, ax: Axes) -> None:
        s = self.style
        selection = self.results.models.selection_frequency.head(ROWS_SHOWN)
        selection = selection.iloc[::-1].reset_index(drop=True)
        panel = self.results.models.panel.set_index("feature")
        n_runs = len(self.results.models.patient_scores)
        x_cutoff, x_scoring, x_end = 128, 190, 205      # text columns, in %

        y = np.arange(len(selection))
        bars = ax.barh(y, selection.selection_pct, height=0.72,
                       edgecolor="#404040", linewidth=0.7,
                       color=[s.modality_colors[m] for m in selection.modality])
        for bar, row in zip(bars, selection.itertuples()):
            bar.set_alpha(1.0 if row.in_panel else 0.35)
            ink = s.ink if row.in_panel else "#909090"
            weight = "bold" if row.in_panel else "normal"
            ax.text(row.selection_pct + 1.5, bar.get_y() + bar.get_height() / 2,
                    f"{row.selection_pct:.0f}%", va="center", ha="left",
                    fontsize=s.annotation_size, color=ink, fontweight=weight)
            if row.feature in panel.index:
                card = panel.loc[row.feature]
                yy = bar.get_y() + bar.get_height() / 2
                ax.text(x_cutoff, yy, card.scores_a_point_when.replace("-", "−"),
                        va="center", ha="left", fontsize=s.annotation_size,
                        color="#404040")
                ax.text(x_scoring, yy, f"{card.pct_patients_scoring:.0f}",
                        va="center", ha="center", fontsize=s.annotation_size,
                        color="#404040")
        header_y = len(selection) - 0.2
        ax.text(x_cutoff, header_y, "Cut-off", va="bottom", ha="left",
                fontsize=s.annotation_size, fontweight="bold")
        ax.text(x_scoring, header_y, "Scoring (%)", va="bottom", ha="center",
                fontsize=s.annotation_size, fontweight="bold")
        in_panel = int(selection.in_panel.sum())
        ax.plot([0, x_end], [len(selection) - in_panel - 0.5] * 2, color="black",
                linestyle="--", linewidth=1.0, clip_on=False)
        ax.set_yticks(y)
        ax.set_yticklabels(selection.label)
        ax.set_xlim(0, x_end)
        ax.set_ylim(-0.6, len(selection) + 0.5)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.spines["bottom"].set_bounds(0, 100)
        ax.set_xlabel(f"Selection frequency across {n_runs} cross-validation runs (%)")
        ax.xaxis.set_label_coords(50 / x_end, -0.09)
