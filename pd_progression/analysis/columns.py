"""
Which columns are biomarkers, which modality each belongs to, and the
readable name to print for it.

Every other module asks a `BiomarkerCatalog` instead of re-deriving this.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List

# A column belongs to the first bucket that has one of its keywords as a whole
# word. Keywords are matched on words, so "average" never matches "age".
KEYWORDS: Dict[str, List[str]] = {
    "identifier": ["pid", "patient id", "subject number", "appid",
                   "unnamed: 0", "date"],
    "clinical": ["updrs", "mmse", "moca", "pd stage", "age", "gender", "onset",
                 "education", "imp", "diagnosis"],
    "speech": ["read time", "score", "pause", "volume", "pitch"],
    "hand": ["tapping"],
    "gait": ["foot", "step", "turning", "knee", "elbow", "core", "duration",
             "round"],
}
MODALITIES = ("speech", "hand", "gait")

# Readable names for the raw column names.
READABLE_NAMES: Dict[str, str] = {
    "average_foot_steps_per_round_mean": "Foot steps per round",
    "average_turning_duration_mean": "Turning duration, mean (s)",
    "turning_duration_gradient_slope_mean": "Turning duration gradient slope",
    "percentage_of_foot_on_ground_mean": "Foot on ground (%)",
    "core_angle_mean_deg": "Trunk (core) angle, mean (deg)",
    "elbow_angle_mean_deg": "Elbow angle, mean (deg)",
    "knee_angle_mean_deg": "Knee angle, mean (deg)",
    "Average duration per round": "Walk duration per round (s)",
    "Average duration variance per round": "Walk duration variance per round",
    "Average Step Length": "Average step length (cm)",
    "Max Step Length": "Maximum step length (cm)",
    "tapping_distance_mean": "Tapping amplitude",
    "tapping_frequency_mean": "Tapping frequency (Hz)",
    "tapping_frequency_change_mean": "Tapping frequency, change within trial",
    "tapping_intensity_mean": "Tapping intensity",
    "tapping_power_mean": "Tapping power",
    "tapping_time_mean": "Tapping cycle time (s)",
    "tapping_time_change_mean": "Tapping cycle time, change within trial",
    "Average pitch": "Pitch, mean (Hz)",
    "pitch change": "Pitch variability",
    "volume change": "Volume variability",
    "pause(%)": "Pause (%)",
    "read time": "Reading duration (s)",
    "score": "Phonetic score",
}
CLINICAL_NAMES: Dict[str, str] = {
    "age_at_onset": "Age at onset",
    "gender": "Sex (male = 1)",
    "pd_stage_2020": "H&Y stage (2020)",
}
# A trailing unit such as " (cm)" is dropped from short labels.
_UNIT = re.compile(r" \((deg|cm|s|Hz|%)\)$")
_WORD_SPLIT = re.compile(r"[^A-Za-z0-9]+")


def classify_columns(columns: Iterable[str]) -> Dict[str, List[str]]:
    """Sort column names into identifier / clinical / speech / hand / gait."""
    buckets: Dict[str, List[str]] = {name: [] for name in KEYWORDS}
    buckets["unclassified"] = []
    for column in columns:
        words = {w.lower() for w in _WORD_SPLIT.split(column) if w}
        bucket = next((name for name, keywords in KEYWORDS.items()
                       if any(all(k in words for k in kw.split())
                              for kw in keywords)),
                      "unclassified")
        buckets[bucket].append(column)
    return buckets


def readable_name(base: str) -> str:
    """'Max Step Length' -> 'Maximum step length (cm)'."""
    if base in READABLE_NAMES:
        return READABLE_NAMES[base]
    text = base.replace("_mean_deg", " angle (deg)").replace("_mean", "")
    text = text.replace("_", " ").strip()
    return text[0].upper() + text[1:] if text else base


def base_name(column: str) -> str:
    """'delta_X' or 'X_2020' or 'X_2025' -> 'X'."""
    if column.startswith("delta_"):
        column = column[len("delta_"):]
    for suffix in ("_2020", "_2025"):
        if column.endswith(suffix):
            column = column[:-len(suffix)]
    return column


class BiomarkerCatalog:
    """The digital biomarkers of one data table.

    A biomarker is a speech, hand (finger tapping) or gait measure recorded
    at both visits. For each one the table has a 2020 level, a 2025 level and
    a five-year change ('delta_').
    """

    def __init__(self, columns: Iterable[str]):
        self.columns = list(columns)
        self.buckets = classify_columns(self.columns)
        self._biomarker_columns = {c for m in MODALITIES
                                   for c in self.buckets[m]}

    # ---- which columns ----------------------------------------------------
    def bases(self) -> List[str]:
        """Biomarkers measured at both visits, e.g. 'Max Step Length'."""
        levels_2020 = {c[:-5] for c in self.columns if c.endswith("_2020")
                       and c in self._biomarker_columns}
        levels_2025 = {c[:-5] for c in self.columns if c.endswith("_2025")
                       and c in self._biomarker_columns}
        return sorted(levels_2020 & levels_2025)

    def changes(self) -> List[str]:
        """The five-year change columns, e.g. 'delta_Max Step Length'."""
        return sorted(c for c in self.columns if c.startswith("delta_")
                      and c in self._biomarker_columns)

    def levels_2020(self) -> List[str]:
        """The 2020 level columns, e.g. 'Max Step Length_2020'."""
        return sorted(c for c in self.columns if c.endswith("_2020")
                      and c in self._biomarker_columns)

    # ---- describing a column ----------------------------------------------
    def modality(self, column: str) -> str:
        """'gait', 'hand', 'speech', or 'other' for clinical inputs."""
        if column in CLINICAL_NAMES:
            return "other"
        base = base_name(column)
        for modality in MODALITIES:
            members = self.buckets.get(modality, [])
            if (base in members or f"{base}_2020" in members
                    or f"delta_{base}" in members):
                return modality
        return "other"

    @staticmethod
    def label(column: str) -> str:
        """Short name for a model input.

        'delta_Max Step Length' -> 'Δ Maximum step length'
        'pause(%)_2020'         -> 'Pause (2020)'
        """
        if column in CLINICAL_NAMES:
            return CLINICAL_NAMES[column]
        short = _UNIT.sub("", readable_name(base_name(column)))
        if column.startswith("delta_"):
            return f"Δ {short}"
        if column.endswith("_2020"):
            return f"{short} (2020)"
        return readable_name(column)
