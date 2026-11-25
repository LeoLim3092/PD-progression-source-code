# pd_progression

The PD digital-biomarker progression study: raw data → results → Figures 1–4.

```powershell
py src/run_pd_progression.py               # everything (about 1 minute)
py src/run_pd_progression.py analysis      # part 1 only
py src/run_pd_progression.py figures       # part 2, from saved results
py src/run_pd_progression.py report        # part 3, from saved results
```

Outputs go to `output/pd_progression/`. Its `patient_data/` folder is
patient-level: never commit or publish it.

## Layout

| Part | Folder | What it does |
|---|---|---|
| — | `config.py` | Study settings shared by all parts: threshold, panel size, bootstrap, model settings |
| 1 | `analysis/` | Data preparation, cohort, statistics, model training and evaluation |
| 2 | `figures/` | One matplotlib figure per file, saved as PNG, SVG and PDF |
| 3 | `tools/` | Paths, console messages, results summary (no science) |

### Part 1: `analysis/`

| File | Class | Job |
|---|---|---|
| `columns.py` | `BiomarkerCatalog` | Which columns are biomarkers; modality; readable names |
| `data_preparation.py` | `ClinicalMetadata`, `VisitRecordings`, `StudyDatasetBuilder` | Raw files → one row per patient (no imputation) |
| `cohort.py` | `CompleteCaseSelector` | Keeps patients with every analysis value |
| `statistics.py` | `Bootstrap`, `LongitudinalChange`, `GroupComparison` | Tests, FDR, confidence intervals |
| `models.py` | `DeltaUpdrsPredictionModel`, `UpdrsProgressionModel`, `ClinicalModel` | The three models |
| `evaluation.py` | `LeaveOneOutStudy`, `ModelResults` | Leave-one-out evaluation, result tables |
| `pipeline.py` | `AnalysisPipeline`, `StudyResults` | Runs part 1; loads the results back |

### Part 2: `figures/`

Every figure is a `StudyFigure` subclass with one method per panel. To restyle
all of them, pass a `FigureStyle` (fonts, sizes, colours, formats). To change
one figure, edit or subclass its panel method. In the SVG and PDF files the
text stays as text, so it can be edited in Illustrator or Inkscape.

| File | Figure |
|---|---|
| `figure1_longitudinal_change.py` | 1: change 2020 → 2025 in every biomarker, by group |
| `figure2_gait_groups.py` | 2: three gait measures across groups |
| `figure3_progression_definition.py` | 3: the ΔUPDRS III ≥ 5 definition |
| `figure4_models.py` | 4: prediction model, ROC, selected panel and cut-offs |

## Verified on 2026-11-25

This package replaces the V6 scripts (`V6/src/`, complete-case version). On the
same data it reproduces them exactly:
- the dataset and cohort;
- the Figure 1 and Figure 2 statistics;
- the selected panel and its cut-offs;
- every patient's prediction and score;
- R², AUCs and all bootstrap confidence intervals.

Left out on purpose, because they appear in no figure:
- model B (the LightGBM classifier);
- the alternative input sets of the prediction model;
- the reliability ceiling;
- the Early Stable vs Early Progressed analysis.
