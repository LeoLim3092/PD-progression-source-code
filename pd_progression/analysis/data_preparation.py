"""
From the raw files in dataset/ to one row per patient.

    ClinicalMetadata   the clinical workbook: UPDRS III, H&Y stage, age, sex,
                       and the keys that link each recording to a patient
    VisitRecordings    the biomarker recordings of one visit (2020 or 2025)
    StudyDatasetBuilder  joins both visits and the clinical data, and adds the
                       five-year changes and the UPDRS III outcome

No value is imputed. Missing values stay missing; the analysis cohort
(cohort.py) keeps only patients with every value it needs.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from ..config import GROUP_COLUMN, SUBJECT_ID
from ..tools.console import Console

# Raw files in dataset/ (read only).
RECORDINGS_2020 = "20260316_follow_study_previous_sample_fillmisshand.csv"
RECORDINGS_2025 = "20260720_followup_2025_features.csv"
METADATA_V1 = "followup_pdmeta.xlsx"
METADATA_V2 = "followup_pdmeta_v2.xlsx"
METADATA_FILLED_UPDRS = "followup_pdmeta_fillupdrs.xlsx"

UPDRS_COLUMNS = ["2020 UPDRS III", "2025 UPDRS III"]
RECOVERED_PREFIX = "2020_recovered_"     # 2020 values recovered in metadata v2

# Old joint-angle features computed with a wrong formula; the corrected mean
# angles (Gait_Angle_Corrected_Wide.csv) replace them.
LEGACY_ANGLE_FEATURES = [
    "Core max angle", "Core min angle",
    "max_knee_angle_thigh_calf_mean", "min_knee_angle_thigh_calf_mean",
    "max_elbow_angle_upperarm_forearm_mean",
    "min_elbow_angle_upperarm_forearm_mean",
]
_STAGE = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}
_SEX = {"m": 1, "male": 1, "1": 1, "1.0": 1, "f": 0, "female": 0, "0": 0,
        "0.0": 0}
_LEFT, _RIGHT = {"left", "l", "lh"}, {"right", "r", "rh"}
_WORD_SPLIT = re.compile(r"[^A-Za-z0-9]+")


def _normalise_appid(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    return re.sub(r"[\s\-]+", "_", str(value).strip().lower())


def _as_date_text(values: pd.Series, fmt: Optional[str] = None) -> pd.Series:
    return pd.to_datetime(values, format=fmt, errors="coerce").dt.strftime("%Y%m%d")


# ===========================================================================
# Clinical metadata
# ===========================================================================

class ClinicalMetadata:
    """The clinical workbook, one row per patient.

    Built from metadata v2, with
      - UPDRS III filled in from the 'fillupdrs' workbook (values present in
        both files must agree, otherwise the run stops), and
      - APPID and Current Age taken from metadata v1 where v2 lacks them.
    """

    def __init__(self, dataset_dir: Path, console: Console):
        self.dataset_dir = dataset_dir
        self.console = console
        self.table = self._load()

    def _read(self, name: str, sheet: str = "Sheet1") -> pd.DataFrame:
        return pd.read_excel(self.dataset_dir / name, sheet_name=sheet)

    def _load(self) -> pd.DataFrame:
        meta = self._read(METADATA_V2)
        meta = self._fill_updrs(meta, self._read(METADATA_FILLED_UPDRS))
        meta = self._backfill_from_v1(meta, self._read(METADATA_V1))
        meta["Date"] = _as_date_text(meta["Date"], "%Y%m%d")
        meta["appid_norm"] = meta["APPID"].apply(_normalise_appid)
        return meta

    def _fill_updrs(self, meta: pd.DataFrame, fill: pd.DataFrame) -> pd.DataFrame:
        """Add the UPDRS III scores of the fill workbook, joined by patient."""
        if fill[SUBJECT_ID].dropna().duplicated().any():
            raise SystemExit("[metadata] duplicate Subject numbers in the "
                             "UPDRS fill workbook")
        donor = fill[[SUBJECT_ID] + UPDRS_COLUMNS].dropna(
            subset=[SUBJECT_ID]).set_index(SUBJECT_ID)
        out = meta.copy()
        for column in UPDRS_COLUMNS:
            old = pd.to_numeric(out[column], errors="coerce")
            new = pd.to_numeric(out[SUBJECT_ID].map(donor[column]),
                                errors="coerce")
            both = old.notna() & new.notna()
            if not np.allclose(old[both], new[both], rtol=1e-6):
                raise SystemExit(f"[metadata] {column}: the two workbooks "
                                 f"disagree; nothing was changed")
            n_new = int((old.isna() & new.notna()).sum())
            out[column] = new.where(new.notna(), old)
            self.console.info(f"{column}: {n_new} scores filled in")
        return out

    def _backfill_from_v1(self, meta: pd.DataFrame, v1: pd.DataFrame) -> pd.DataFrame:
        """Take APPID and Current Age from v1 where v2 has them blank.

        The two workbooks list the same patients in the same order, so this is
        a row-by-row fill; the run stops if that is no longer true.
        """
        if len(v1) != len(meta) or not v1[SUBJECT_ID].astype(str).equals(
                meta[SUBJECT_ID].astype(str)):
            raise SystemExit("[metadata] v1 and v2 no longer list the same "
                             "patients in the same order")
        out = meta.copy()
        for column in ("APPID", "Current Age"):
            if column not in out.columns:
                out[column] = v1[column].to_numpy()
            else:
                gap = out[column].isna() & v1[column].notna()
                out.loc[gap, column] = v1.loc[gap, column].to_numpy()
        return out

    # ---- per-patient clinical variables -----------------------------------
    def clinical_variables(self) -> pd.DataFrame:
        """Age, sex, H&Y stage, cognition and UPDRS III, plus the group."""
        meta = self.table.dropna(subset=[SUBJECT_ID]).drop_duplicates(
            subset=[SUBJECT_ID])
        number = lambda column: pd.to_numeric(meta.get(column), errors="coerce")  # noqa: E731
        table = pd.DataFrame({
            SUBJECT_ID: meta[SUBJECT_ID],
            "gender": meta["Gender"].apply(self._sex),
            "current_age": number("Current Age"),
            "age_at_onset": number("Age at onset"),
            "years_of_education": number("Years of edu"),
            "pd_stage_2020": meta["2020 PD stage"].apply(self._stage),
            "pd_stage_2025": meta["2025 PD stage"].apply(self._stage),
            "mmse_2020": number("2020 MMSE"),
            "mmse_2025": number("2025 MMSE"),
            "moca_2025": number("2025 MoCA"),
            "updrs_iii_2020": number("2020 UPDRS III"),
            "updrs_iii_2025": number("2025 UPDRS III"),
            "clinical_impression_2020": meta["2020 Imp"].astype("string"),
            "clinical_impression_2025": meta["2025 Imp"].astype("string")
                                          .replace("-", pd.NA),
        })
        table[GROUP_COLUMN] = [self.clinical_group(a, b) for a, b in
                               zip(table.pd_stage_2020, table.pd_stage_2025)]
        return table.reset_index(drop=True)

    def follow_up_years(self) -> pd.DataFrame:
        """Years between the 2020 and the 2025/26 visit, per patient."""
        start = pd.to_datetime(self.table["first F/U Date"], errors="coerce")
        end = pd.to_datetime(self.table["2025/26 F/U Date"], errors="coerce")
        table = pd.DataFrame({SUBJECT_ID: self.table[SUBJECT_ID],
                              "Followup_Years": (end - start).dt.days / 365.25})
        return table.dropna(subset=[SUBJECT_ID]).drop_duplicates(subset=[SUBJECT_ID])

    @staticmethod
    def clinical_group(stage_2020: float, stage_2025: float) -> str:
        """Early (H&Y 1-2) or advanced (H&Y > 2) at each visit:

            early -> early        'Non-progress'  (Early Stable)
            early -> advanced     'Progression'   (Early Progressed)
            advanced -> advanced  'Advanced PD'
            anything else         'unclassified'
        """
        if pd.isna(stage_2020) or pd.isna(stage_2025):
            return "unclassified"
        early_then, early_now = stage_2020 in (1, 2), stage_2025 in (1, 2)
        if early_then and early_now:
            return "Non-progress"
        if early_then and stage_2025 > 2:
            return "Progression"
        if stage_2020 > 2 and stage_2025 > 2:
            return "Advanced PD"
        return "unclassified"

    @staticmethod
    def _stage(value: object) -> float:
        """'II,R' (stage, side) -> 2.0."""
        if pd.isna(value):
            return np.nan
        if isinstance(value, (int, float)):
            return float(value)
        return float(_STAGE.get(str(value).split(",")[0].strip().upper(), np.nan))

    @staticmethod
    def _sex(value: object) -> float:
        """Male = 1, female = 0; anything else is missing."""
        if pd.isna(value):
            return np.nan
        return float(_SEX.get(str(value).strip().lower(), np.nan))


# ===========================================================================
# Biomarker recordings of one visit
# ===========================================================================

class VisitRecordings:
    """The biomarker recordings of one visit, one row per patient.

    Left and right measurements of the same feature are averaged. When only
    one side was recorded, that side's value is used.
    """

    def __init__(self, year: int, table: pd.DataFrame, id_columns: List[str],
                 console: Console):
        self.year = year
        self.table = table
        self.id_columns = id_columns
        self.console = console

    @classmethod
    def load_2020(cls, dataset_dir: Path, metadata: ClinicalMetadata,
                  console: Console) -> "VisitRecordings":
        table = pd.read_csv(dataset_dir / RECORDINGS_2020)
        visit = cls(2020, table, ["Date", "PID"], console)
        visit.fill_recovered_values(metadata.table)
        return visit

    @classmethod
    def load_2025(cls, dataset_dir: Path, console: Console) -> "VisitRecordings":
        table = pd.read_csv(dataset_dir / RECORDINGS_2025)
        table = table.rename(columns={table.columns[0]: "APPID"})
        return cls(2025, table, ["APPID"], console)

    def fill_recovered_values(self, meta: pd.DataFrame) -> None:
        """Fill gaps in the 2020 recordings with the values that metadata v2
        recovered. A recorded value is never overwritten."""
        targets = {c: c[len(RECOVERED_PREFIX):] for c in meta.columns
                   if c.startswith(RECOVERED_PREFIX)
                   and c[len(RECOVERED_PREFIX):] in self.table.columns}
        keys = meta.dropna(subset=["Date", "PID"]).drop_duplicates(
            subset=["Date", "PID"])
        rows = pd.DataFrame({"Date": _as_date_text(self.table["Date"]),
                             "PID": self.table["PID"]})
        donor = rows.merge(keys[["Date", "PID"] + list(targets)],
                           on=["Date", "PID"], how="left")
        filled = Counter()
        for source, target in targets.items():
            value = pd.to_numeric(donor[source], errors="coerce").to_numpy()
            gap = self.table[target].isna().to_numpy() & pd.notna(value)
            self.table.loc[gap, target] = value[gap]
            filled[target] = int(gap.sum())
        self.console.info(f"2020: {sum(filled.values())} recovered values "
                          f"filled in")

    def average_left_and_right(self) -> None:
        """Replace each left/right column pair with their mean, '<name>_mean'."""
        pairs = {}
        for column in self.table.columns:
            if (column in self.id_columns
                    or not pd.api.types.is_numeric_dtype(self.table[column])):
                continue
            words = [w for w in _WORD_SPLIT.split(column) if w]
            for i, word in enumerate(words):
                side = ("left" if word.lower() in _LEFT else
                        "right" if word.lower() in _RIGHT else None)
                if side:
                    key = "_".join(w.lower() for w in words[:i] + words[i + 1:])
                    pairs.setdefault(key, {"left": [], "right": []})[side].append(column)
                    break
        for key, sides in pairs.items():
            if len(sides["left"]) != 1 or len(sides["right"]) != 1:
                continue                     # ambiguous: leave untouched
            left, right = sides["left"][0], sides["right"][0]
            both = self.table[[left, right]].astype(float)
            self.table[f"{key}_mean"] = both.mean(axis=1)   # one side if needed
            self.table = self.table.drop(columns=[left, right])

    def link_to_patients(self, metadata: ClinicalMetadata) -> pd.DataFrame:
        """Attach the patient's Subject number; unlinked recordings are dropped.

        2020 recordings are linked by visit date and PID, 2025 by APPID.
        """
        table = self.table.copy()
        meta = metadata.table.dropna(subset=[SUBJECT_ID])
        if self.year == 2020:
            table["Date"] = _as_date_text(table["Date"])
            keys = meta.drop_duplicates(subset=["Date", "PID"])
            table = table.merge(keys[["Date", "PID", SUBJECT_ID]],
                                on=["Date", "PID"], how="left")
            drop = ["Date", "PID"]
        else:
            table["appid_norm"] = table["APPID"].apply(_normalise_appid)
            keys = meta.drop_duplicates(subset=["appid_norm"])
            table = table.merge(keys[["appid_norm", SUBJECT_ID]],
                                on="appid_norm", how="left")
            drop = ["APPID", "appid_norm"]
        linked = table[SUBJECT_ID].notna()
        self.console.info(f"{self.year}: {int(linked.sum())} of {len(table)} "
                          f"recordings linked to a patient")
        return table[linked].drop(columns=drop)


# ===========================================================================
# The study dataset
# ===========================================================================

class StudyDatasetBuilder:
    """One row per patient: both visits, five-year changes, clinical data."""

    def __init__(self, dataset_dir: Path, corrected_angles_file: Path,
                 console: Console):
        self.dataset_dir = dataset_dir
        self.corrected_angles_file = corrected_angles_file
        self.console = console

    def build(self) -> pd.DataFrame:
        metadata = ClinicalMetadata(self.dataset_dir, self.console)
        visit_2020 = VisitRecordings.load_2020(self.dataset_dir, metadata,
                                               self.console)
        visit_2025 = VisitRecordings.load_2025(self.dataset_dir, self.console)
        for visit in (visit_2020, visit_2025):
            visit.average_left_and_right()

        data = self._join_visits(visit_2020.link_to_patients(metadata),
                                 visit_2025.link_to_patients(metadata))
        data = data.merge(metadata.clinical_variables(), on=SUBJECT_ID,
                          how="left")
        data = self._add_corrected_angles(data)
        data = self._add_changes(data)
        data = data.merge(metadata.follow_up_years(), on=SUBJECT_ID, how="left")
        data = self._add_updrs_outcome(data)
        self.console.info(f"dataset: {len(data)} patients, "
                          f"{data.shape[1]} columns (not imputed)")
        return data

    @staticmethod
    def _join_visits(rows_2020: pd.DataFrame, rows_2025: pd.DataFrame) -> pd.DataFrame:
        """Suffix every column with its year and join on the patient."""
        left = rows_2020.set_index(SUBJECT_ID).add_suffix("_2020")
        right = rows_2025.set_index(SUBJECT_ID).add_suffix("_2025")
        return left.join(right, how="outer").reset_index()

    def _add_corrected_angles(self, data: pd.DataFrame) -> pd.DataFrame:
        """Join the corrected mean joint angles and drop the old angle features."""
        angles = pd.read_csv(self.corrected_angles_file)
        angles[SUBJECT_ID] = pd.to_numeric(angles[SUBJECT_ID], errors="coerce")
        data = data.merge(angles, on=SUBJECT_ID, how="left")
        legacy = [f"{base}_{year}" for base in LEGACY_ANGLE_FEATURES
                  for year in (2020, 2025)]
        return data.drop(columns=[c for c in legacy if c in data.columns])

    @staticmethod
    def _add_changes(data: pd.DataFrame) -> pd.DataFrame:
        """For every measure recorded at both visits:
        delta_X = X_2025 - X_2020, percent_change_X = delta / X_2020 * 100."""
        bases = sorted({c[:-5] for c in data.columns if c.endswith("_2020")}
                       & {c[:-5] for c in data.columns if c.endswith("_2025")})
        new_columns = {}
        for base in bases:
            before, after = data[f"{base}_2020"], data[f"{base}_2025"]
            if not (pd.api.types.is_numeric_dtype(before)
                    and pd.api.types.is_numeric_dtype(after)):
                continue
            before, after = before.astype(float), after.astype(float)
            new_columns[f"delta_{base}"] = after - before
            new_columns[f"percent_change_{base}"] = (
                (after - before) / before * 100).where(before != 0, np.nan)
        return pd.concat([data, pd.DataFrame(new_columns, index=data.index)],
                         axis=1)

    @staticmethod
    def _add_updrs_outcome(data: pd.DataFrame) -> pd.DataFrame:
        """The outcome: change in UPDRS III, 2025 minus 2020."""
        data = data.copy()
        data["Baseline_UPDRS"] = data["updrs_iii_2020"]
        data["Followup_UPDRS"] = data["updrs_iii_2025"]
        data["Delta_UPDRS"] = data["Followup_UPDRS"] - data["Baseline_UPDRS"]
        yearly = data["Delta_UPDRS"] / data["Followup_Years"]
        data["Annual_Delta_UPDRS"] = yearly.where(data["Followup_Years"] != 0)
        return data
