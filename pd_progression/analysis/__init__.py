"""
Part 1: data preparation, model training and model evaluation.

    columns.py           which columns are biomarkers; readable names
    data_preparation.py  raw files -> one row per patient (no imputation)
    cohort.py            complete-case analysis cohort
    statistics.py        tests, FDR, bootstrap confidence intervals
    models.py            the three models
    evaluation.py        leave-one-out evaluation of the models
    pipeline.py          runs all of the above and saves the result tables
"""
from .pipeline import AnalysisPipeline, StudyResults  # noqa: F401
