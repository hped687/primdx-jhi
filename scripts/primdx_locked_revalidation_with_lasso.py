# -*- coding: utf-8 -*-
"""
PrimDx locked-model revalidation
================================

Purpose
-------
1. Evaluate prespecified PrimDx feature sets using leakage-free nested 5-fold CV.
2. Fit the locked algorithm on the complete development cohort.
3. Evaluate it once on a completely untouched held-out cohort.
4. Save out-of-fold and held-out probabilities for downstream clinical/immune
   association analyses.

Expected input orientation
--------------------------
Expression CSVs: genes in rows, samples in columns; first column is the gene ID.
Legacy metadata CSV: samples in rows; first column is the sample ID.
Combined-expression labels are generated from the 500/600/700 series rule.

Important
---------
- The held-out samples must never have been used to select features, tune the
  algorithm, choose the ensemble, choose the probability threshold, or inspect
  performance.
- The primary PrimDx analysis uses locked feature sets and does not reselect them.
- An additional exploratory LASSO analysis performs feature selection entirely
  within the development-cohort CV folds; it does not alter the primary result.
- Scaling and optional SMOTE occur inside each resampling fold.

Revision notes (JHI reviewer round 1)
-------------------------------------
Added in response to reviewer comments. Nothing below changes the locked
feature sets, hyperparameter grid, calibration method or 0.60 threshold.

- Participant-level independence (Reviewer 1, comment 1). The clinical record
  flags several 700-series samples as repeat samples from participants who
  already contributed a 200-series/IMM sample. PARTICIPANT_ALIASES maps each
  repeat sample to the participant's first sample ID. With
  REPEAT_SAMPLE_POLICY = "group", all samples from one participant are kept in
  the same outer, inner and calibration fold, and development/held-out
  overlap at the participant level is reported instead of being silently
  missed (the previous overlap check compared sample IDs only).
- Two held-out sensitivity analyses are run automatically when a held-out
  participant also has a development sample: (A) the locked model evaluated
  after excluding those held-out participants; (B) the same locked
  specification refitted after removing those participants' earlier samples
  from development, then evaluated in all held-out participants.
- Calibration slope and calibration-in-the-large are reported with bootstrap
  confidence intervals (Reviewer 1, comment 2).
- The locked feature sets (with gene symbols where available) and the mean
  standardised coefficients of the final fitted models are exported so the
  authors can decide what to disclose (Reviewer 1 comment 2, Reviewer 2
  comment 3).
- The nested whole-transcriptome LASSO uses the same participant-grouped
  folds, is compared with the locked-feature out-of-fold result by paired
  bootstrap, and can optionally be evaluated once in the held-out cohort.

Clinical-record analyses (genetic confirmation, clinical status at sampling,
laboratory-only comparator models, precision/power) are in
primdx_reviewer_analyses.py, which reads the outputs of this script.
"""

# %% Imports
from __future__ import annotations
import os
import re
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

try:
    import imblearn
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install imbalanced-learn: python -m pip install imbalanced-learn") from exc


# %% User configuration: edit these paths and column names
# Each path can also be supplied through an environment variable of the same
# name prefixed with PRIMDX_ (for example PRIMDX_OUTPUT_DIR), which avoids
# editing this file when the analysis is run on another machine.
def _configured_path(name: str, default: Path) -> Path:
    override = os.environ.get(f"PRIMDX_{name}")
    return Path(override) if override else default


# Defaults are relative to the repository: put the input files in data/ and the
# results are written to results/.
REPO_ROOT = Path(__file__).resolve().parent.parent

BASE_DIR = _configured_path("BASE_DIR", REPO_ROOT / "data")

DEVELOPMENT_EXPRESSION_CSV = _configured_path(
    "DEVELOPMENT_EXPRESSION_CSV", BASE_DIR / "pid-log2tpm-Emma-Holly.csv"
)
DEVELOPMENT_METADATA_CSV = _configured_path(
    "DEVELOPMENT_METADATA_CSV", BASE_DIR / "metadata.csv"
)

# The attached combined_expression.csv contains the 500-, 600- and 700-series
# samples as raw TPM. These samples are labelled from their numeric series and
# then split using the prespecified held-out ID list below.
COMBINED_EXPRESSION_CSV = _configured_path(
    "COMBINED_EXPRESSION_CSV", BASE_DIR / "combined_expression.csv"
)

OUTPUT_DIR = _configured_path("OUTPUT_DIR", REPO_ROOT / "results")

LABEL_COLUMN = "Group"
POSITIVE_LABELS = {"PID"}
NEGATIVE_LABELS = {"Healthy", "Bronch", "non-PID"}

# Only these participants are held out. Every other eligible sample in
# combined_expression.csv is added to the development cohort.
HELDOUT_NUMERIC_IDS: set[int] = {
    502, 505, 506, 507,
    614, 615, 617, 618, 619, 620, 621, 622, 623, 624, 625, 627, 628, 630,
    705, 706, 707, 708, 709, 710, 712, 713, 715,
}

# Apply only documented, prespecified technical/QC exclusions. Exclusions are
# removed before the development/held-out split. ID 601 is not held out, so it
# would otherwise be added to development.
EXCLUDE_COMBINED_NUMERIC_IDS: set[int] = {601}

# Repeat samples from the same participant.
# Source: Blood_Count_and_Drug_Info.xlsx, columns "Duplicate?" and the free-text
# note column ("DUPLICATE - same as patient ..."). Key = repeat sample ID,
# value = the same participant's first sample ID. CHECK THIS MAP against the
# master participant list before the final run, and write the first-sample IDs
# exactly as they appear in the development expression file.
PARTICIPANT_ALIASES: dict[str, str] = {
    "RMHIMM702": "RMHIMM212",
    "RMHIMM705": "RMHIMM204",
    "RMHIMM706": "RMHIMM215",
    "RMHIMM710": "RMHIMM208",
    "RMHIMM712": "RMHIMM219",
    "RMHIMM713": "RMHIMM220",
    "RMHIMM714": "IMM002",
}

# "group"  = keep every sample from one participant in the same CV fold and
#            report participant-level development/held-out overlap (default).
# "ignore" = treat every sample as independent, reproducing the analysis as
#            first submitted. Overlap is still reported.
REPEAT_SAMPLE_POLICY = "group"

# Run the two held-out sensitivity analyses described in the module docstring
# whenever a held-out participant also contributed a development sample.
RUN_STRICT_INDEPENDENCE_SENSITIVITY = True

# Optional columns. Set to None when not available.
# NCFB must be a separate yes/no column because PID participants may also have NCFB.
NCFB_COLUMN: str | None = "NCFB"
BATCH_COLUMN: str | None = "Batch"

# Locked operating point. Keep 0.60 only if it was prespecified before evaluation.
LOCKED_THRESHOLD = 0.60

OUTER_FOLDS = 5
INNER_FOLDS = 5
CALIBRATION_FOLDS = 3
RANDOM_STATE = 42
N_BOOTSTRAP = 2000
N_JOBS = -1  # Set to 1 if Windows multiprocessing causes problems.

# The current code used SMOTE. For a cleaner sensitivity analysis, rerun with False.
USE_SMOTE = True
SMOTE_K_NEIGHBORS = 1

# Tune discrimination, then evaluate all metrics at the locked threshold.
TUNING_METRIC = "roc_auc"
C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]


# Exploratory whole-transcriptome LASSO feature selection. This analysis is
# development-only and does not change the locked PrimDx model or its held-out
# evaluation. By default, all non-zero-variance genes are offered to LASSO.
# A fold-local top-variance limit can be enabled later if runtime is excessive.
RUN_EXPLORATORY_LASSO = True
LASSO_C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
LASSO_MAX_CANDIDATE_GENES: int | None = None  # None = evaluate all non-zero-variance genes.
LASSO_ALWAYS_INCLUDE_LOCKED_GENES = False
LASSO_MAX_ITER = 20000
LASSO_COEFFICIENT_TOLERANCE = 1e-8
LASSO_THRESHOLD = 0.50
LASSO_N_JOBS = 1  # Safer on Windows for a high-dimensional expression matrix.
LASSO_CLASS_WEIGHT: str | None = "balanced"

# When True, the single development-only LASSO model is applied once to the
# held-out cohort. Feature selection, tuning and fitting never see held-out
# data, so this gives a held-out estimate for a pipeline whose feature
# selection is demonstrably independent of the evaluation cohort. It is
# reported as a secondary analysis and does not replace the PrimDx result.
LASSO_EVALUATE_HELDOUT = False


# %% Locked feature sets
# The PrimDx transcript identities are proprietary to Immunosis Pty Ltd and are
# NOT stored in this repository. They are read from a JSON file of the form
#   {"13F": ["ENSG...", ...], "47F": [...], "111F": [...]}
# (see config/feature_sets.example.json). The key order is the component order
# used throughout the analysis. Researchers granted access to the controlled
# dataset receive this file with the data. Set PRIMDX_FEATURE_SETS_FILE to use
# a file in another location.
FEATURE_SETS_FILE = _configured_path(
    "FEATURE_SETS_FILE", REPO_ROOT / "config" / "feature_sets.json"
)


def load_feature_sets(path: Path) -> dict[str, list[str]]:
    """Read the locked feature sets; return {} if the file is absent."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path} must contain a non-empty JSON object.")
    sets: dict[str, list[str]] = {}
    for name, genes in raw.items():
        if not isinstance(genes, list) or not genes:
            raise ValueError(f"Feature set {name!r} in {path} must be a non-empty list.")
        sets[str(name)] = [str(gene).split(".", 1)[0].strip() for gene in genes]
    return sets


FEATURE_SETS: dict[str, list[str]] = load_feature_sets(FEATURE_SETS_FILE)


def require_feature_sets() -> None:
    """Stop with a clear message when the locked feature-set file is missing."""
    if not FEATURE_SETS:
        raise FileNotFoundError(
            f"Locked feature-set file not found: {FEATURE_SETS_FILE}. "
            "Copy the feature_sets.json supplied with the controlled-access data "
            "into config/, or set PRIMDX_FEATURE_SETS_FILE. See README.md."
        )


# Filled in main() with the complete development sample list so that held-out
# predictions can be flagged when the participant also has a development sample,
# including in the refit that removes those development samples.
DEVELOPMENT_SAMPLE_IDS_FOR_OVERLAP: list[Any] = []


@dataclass
class CohortData:
    expression: pd.DataFrame  # samples x genes
    metadata: pd.DataFrame
    y: np.ndarray
    sample_ids: np.ndarray
    split_strata: np.ndarray

def numeric_sample_id(value: object) -> int:
    """Return the participant number from RMHIMM502.0A, ID502, or 502."""
    text = str(value).strip().upper()
    match = re.fullmatch(
        r"(?:(?:RMHIMM|ID)\s*)?0*(\d+)(?:\.0A?)?",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        raise ValueError(
            f"Could not extract a numeric sample ID from {value!r}. "
            "Expected a number optionally prefixed by RMHIMM or ID."
        )
    return int(match.group(1))


def participant_key(value: object) -> str:
    """Canonical key for overlap checking without conflating RCHIMM/IMM IDs."""
    text = str(value).strip().upper()
    if re.fullmatch(r"(?:(?:RMHIMM|ID)\s*)?0*\d+(?:\.0A?)?", text):
        return f"NUM:{numeric_sample_id(text)}"
    return "TEXT:" + re.sub(r"\.0A$", "", text, flags=re.IGNORECASE)


def _alias_keys() -> dict[str, str]:
    return {
        participant_key(repeat): participant_key(first)
        for repeat, first in PARTICIPANT_ALIASES.items()
    }


def participant_group(value: object) -> str:
    """Participant-level key: repeat samples map to the first sample's key."""
    key = participant_key(value)
    return _alias_keys().get(key, key)


def participant_groups(sample_ids: Iterable[Any]) -> np.ndarray:
    aliases = _alias_keys()
    keys = [participant_key(sample) for sample in sample_ids]
    return np.asarray([aliases.get(key, key) for key in keys], dtype=object)


def stratified_participant_splits(
    strata: np.ndarray,
    groups: np.ndarray | None,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified K-fold splits that never separate one participant's samples.

    The folds are the ordinary StratifiedKFold folds for this seed. When a
    participant has more than one sample, the later samples are moved into the
    fold of that participant's first sample. With no repeat samples (or with
    REPEAT_SAMPLE_POLICY = "ignore") the result is identical to StratifiedKFold,
    so the analysis as first submitted is reproduced exactly.
    """
    strata = np.asarray(strata)
    n = len(strata)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = [
        (np.asarray(train), np.asarray(valid))
        for train, valid in cv.split(np.zeros(n), strata)
    ]
    if REPEAT_SAMPLE_POLICY != "group" or groups is None:
        return splits

    groups = np.asarray(groups, dtype=object)
    if len(groups) != n:
        raise ValueError("groups and strata must have the same length.")
    if len(pd.unique(groups)) == n:
        return splits

    fold_of = np.full(n, -1, dtype=int)
    for fold, (_, valid) in enumerate(splits):
        fold_of[valid] = fold
    first_fold: dict[Any, int] = {}
    for position, group in enumerate(groups):
        if group in first_fold:
            fold_of[position] = first_fold[group]
        else:
            first_fold[group] = int(fold_of[position])

    index = np.arange(n)
    regrouped = [
        (index[fold_of != fold], index[fold_of == fold])
        for fold in range(n_splits)
    ]
    for train, valid in regrouped:
        if len(valid) == 0 or len(train) == 0:
            raise ValueError("Participant grouping produced an empty CV fold.")
    return regrouped


def subset_cohort(cohort: "CohortData", keep: np.ndarray) -> "CohortData":
    """Return the cohort restricted to the rows where keep is True."""
    keep = np.asarray(keep, dtype=bool)
    metadata = cohort.metadata.loc[keep].copy()
    y = cohort.y[keep]
    return CohortData(
        expression=cohort.expression.loc[keep].copy(),
        metadata=metadata,
        y=y,
        sample_ids=cohort.sample_ids[keep],
        split_strata=make_split_strata(metadata, y),
    )


def strip_ensembl_versions(values: Iterable[Any]) -> pd.Index:
    """Remove Ensembl version suffixes such as '.12'."""
    return pd.Index([str(v).split(".", 1)[0].strip() for v in values])


def clean_expression(
    raw: pd.DataFrame,
    cohort_name: str,
    raw_tpm: bool = False,
) -> pd.DataFrame:
    """Clean genes x samples data and return samples x locked genes."""
    data = raw.copy()
    data.index = strip_ensembl_versions(data.index)

    # combined_expression.csv has a second annotation column named Symbol.
    annotation_columns = [
        column
        for column in data.columns
        if str(column).strip().lower()
        in {"symbol", "gene_symbol", "gene symbol", "gene name"}
    ]
    if annotation_columns:
        data = data.drop(columns=annotation_columns)

    required_genes = sorted(set().union(*FEATURE_SETS.values()))
    missing_genes = sorted(set(required_genes) - set(data.index))
    if missing_genes:
        raise KeyError(
            f"{cohort_name} expression data are missing {len(missing_genes)} "
            f"locked genes. First missing genes: {missing_genes[:10]}"
        )

    # Only locked genes are needed. This also prevents unrelated annotation
    # columns or unused-gene missing values from stopping the analysis.
    data = data.loc[data.index.isin(required_genes)].copy()
    data = data.apply(pd.to_numeric, errors="coerce")

    if data.isna().any().any():
        bad_mask = data.isna()
        bad_total = int(bad_mask.sum().sum())
        examples: list[str] = []
        for gene_pos, sample_pos in zip(*np.where(bad_mask.to_numpy())):
            examples.append(
                f"{data.index[gene_pos]} / {data.columns[sample_pos]}"
            )
            if len(examples) == 10:
                break
        raise ValueError(
            f"{cohort_name} contains {bad_total} missing/non-numeric values "
            "within locked genes. Examples: " + "; ".join(examples)
        )

    if data.index.duplicated().any():
        # Reproduce the existing duplicate-gene rule: retain the row with the
        # largest total expression across samples.
        row_sums = data.sum(axis=1)
        order = np.argsort(-row_sums.to_numpy(), kind="stable")
        data = data.iloc[order]
        data = data.loc[~data.index.duplicated(keep="first")]

    data = data.reindex(required_genes)

    if raw_tpm:
        if (data < 0).any().any():
            raise ValueError(f"{cohort_name} contains negative TPM values.")
        data = np.log2(data + 1.0)

    return data.T.astype(float)


def map_binary_outcome(series: pd.Series) -> np.ndarray:
    labels = series.astype(str).str.strip()
    unknown = sorted(set(labels) - POSITIVE_LABELS - NEGATIVE_LABELS)
    if unknown:
        raise ValueError(
            f"Unmapped labels in {LABEL_COLUMN}: {unknown}. "
            f"Positive={sorted(POSITIVE_LABELS)}; negative={sorted(NEGATIVE_LABELS)}"
        )
    return labels.isin(POSITIVE_LABELS).astype(int).to_numpy()


def make_split_strata(metadata: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Prefer original clinical groups so PID/Healthy/Bronch are represented."""
    original = metadata[LABEL_COLUMN].astype(str).str.strip()
    counts = original.value_counts()
    if len(counts) > 1 and counts.min() >= OUTER_FOLDS:
        return original.to_numpy()
    return y.astype(str)


def load_development_cohort(
    expression_path: Path,
    metadata_path: Path,
) -> CohortData:
    if not expression_path.exists():
        raise FileNotFoundError(
            f"Development expression file not found: {expression_path}"
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Development metadata file not found: {metadata_path}"
        )

    expression = clean_expression(
        pd.read_csv(expression_path, index_col=0),
        cohort_name="development",
        raw_tpm=False,
    )
    metadata = pd.read_csv(
        metadata_path,
        index_col=0,
        encoding="ISO-8859-1",
    )
    expression.index = expression.index.astype(str).str.strip()
    metadata.index = metadata.index.astype(str).str.strip()

    if LABEL_COLUMN not in metadata.columns:
        raise KeyError(
            f"Development metadata lacks required column '{LABEL_COLUMN}'."
        )

    common = expression.index.intersection(metadata.index, sort=False)
    if len(common) == 0:
        raise ValueError(
            "No matching sample IDs between development expression and metadata."
        )

    omitted_expr = expression.index.difference(common)
    omitted_meta = metadata.index.difference(common)
    print(
        f"[DEVELOPMENT] expression profiles={len(expression)}; "
        f"metadata rows={len(metadata)}; matched={len(common)}."
    )
    if len(omitted_expr) or len(omitted_meta):
        print(
            f"[WARNING] development: {len(omitted_expr)} expression-only and "
            f"{len(omitted_meta)} metadata-only samples omitted."
        )
        if len(omitted_expr):
            print(f"[WARNING] expression-only IDs: {omitted_expr.tolist()}")
        if len(omitted_meta):
            print(f"[WARNING] metadata-only IDs: {omitted_meta.tolist()}")

    expression = expression.loc[common]
    metadata = metadata.loc[common].copy()
    metadata["data_source"] = "legacy_development"
    y = map_binary_outcome(metadata[LABEL_COLUMN])

    if len(np.unique(y)) != 2:
        raise ValueError("Development data must contain PID and non-PID samples.")

    return CohortData(
        expression=expression,
        metadata=metadata,
        y=y,
        sample_ids=expression.index.to_numpy(),
        split_strata=make_split_strata(metadata, y),
    )


def combined_label_from_number(number: int) -> tuple[str, int, str]:
    """Label combined-expression samples from the supplied series rule."""
    series = number // 100
    if series == 5:
        return "Healthy", 0, "500-series"
    if series == 6:
        return "Bronch", 0, "600-series"
    if series == 7:
        return "PID", 1, "700-series"
    raise ValueError(
        f"Combined-expression sample number {number} is outside the expected "
        "500/600/700 series."
    )


def _cohort_from_expression_and_records(
    expression: pd.DataFrame,
    records: list[dict[str, Any]],
    cohort_name: str,
) -> CohortData:
    """Create a CohortData object from an expression subset and generated labels."""
    if not records:
        raise ValueError(f"No samples were assigned to the {cohort_name} cohort.")

    metadata = pd.DataFrame.from_records(records).set_index("sample_id")
    metadata = metadata.loc[expression.index]
    y = metadata["true_label"].to_numpy(dtype=int)

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"{cohort_name} must contain both PID and non-PID samples; "
            f"observed labels={sorted(np.unique(y).tolist())}."
        )

    return CohortData(
        expression=expression,
        metadata=metadata,
        y=y,
        sample_ids=expression.index.to_numpy(),
        split_strata=make_split_strata(metadata, y),
    )


def load_and_split_combined_expression(
    expression_path: Path,
) -> tuple[CohortData, CohortData]:
    """Load combined_expression.csv and split it by the fixed held-out ID list.

    Labelling rule:
      * 500-series = Healthy
      * 600-series = Bronch
      * 700-series = PID

    Only HELDOUT_NUMERIC_IDS are assigned to the held-out cohort. All other
    eligible, non-excluded samples are assigned to supplemental development.
    """
    if not expression_path.exists():
        raise FileNotFoundError(
            f"Combined expression file not found: {expression_path}"
        )

    expression = clean_expression(
        pd.read_csv(expression_path, index_col=0),
        cohort_name="combined expression",
        raw_tpm=True,
    )
    expression.index = expression.index.astype(str).str.strip()

    seen_numbers: dict[int, str] = {}
    dev_ids: list[str] = []
    heldout_ids: list[str] = []
    dev_records: list[dict[str, Any]] = []
    heldout_records: list[dict[str, Any]] = []
    excluded_ids: list[str] = []

    for sample_id in expression.index:
        number = numeric_sample_id(sample_id)
        if number in seen_numbers:
            raise ValueError(
                f"Duplicate participant number {number} in combined expression: "
                f"{seen_numbers[number]!r} and {sample_id!r}."
            )
        seen_numbers[number] = sample_id

        group, label, series_name = combined_label_from_number(number)

        if number in EXCLUDE_COMBINED_NUMERIC_IDS:
            excluded_ids.append(sample_id)
            print(
                f"[QC EXCLUSION] combined expression: excluding {sample_id} "
                f"(numeric ID {number})"
            )
            continue

        is_heldout = number in HELDOUT_NUMERIC_IDS
        record = {
            "sample_id": sample_id,
            "numeric_id": number,
            LABEL_COLUMN: group,
            "series": series_name,
            "true_label": label,
            "data_source": (
                "combined_expression_heldout"
                if is_heldout
                else "combined_expression_development"
            ),
        }

        if is_heldout:
            heldout_ids.append(sample_id)
            heldout_records.append(record)
        else:
            dev_ids.append(sample_id)
            dev_records.append(record)

    expected_heldout = HELDOUT_NUMERIC_IDS - EXCLUDE_COMBINED_NUMERIC_IDS
    observed_heldout = {
        numeric_sample_id(sample_id) for sample_id in heldout_ids
    }
    missing_heldout = sorted(expected_heldout - observed_heldout)
    unexpected_heldout = sorted(observed_heldout - expected_heldout)
    if missing_heldout or unexpected_heldout:
        raise ValueError(
            "Combined-expression held-out split does not match the prespecified "
            f"ID list. Missing={missing_heldout}; unexpected={unexpected_heldout}."
        )

    dev_expression = expression.loc[dev_ids]
    heldout_expression = expression.loc[heldout_ids]

    supplemental_dev = _cohort_from_expression_and_records(
        dev_expression,
        dev_records,
        cohort_name="supplemental development",
    )
    heldout = _cohort_from_expression_and_records(
        heldout_expression,
        heldout_records,
        cohort_name="held-out",
    )

    print(
        f"[COMBINED] raw samples={len(expression)}; "
        f"supplemental development={len(supplemental_dev.y)}; "
        f"held-out={len(heldout.y)}; excluded={len(excluded_ids)}."
    )
    print(
        f"[COMBINED DEVELOPMENT] Healthy="
        f"{int((supplemental_dev.metadata[LABEL_COLUMN] == 'Healthy').sum())}, "
        f"Bronch={int((supplemental_dev.metadata[LABEL_COLUMN] == 'Bronch').sum())}, "
        f"PID={int((supplemental_dev.metadata[LABEL_COLUMN] == 'PID').sum())}."
    )
    print(
        f"[HELD-OUT] Healthy="
        f"{int((heldout.metadata[LABEL_COLUMN] == 'Healthy').sum())}, "
        f"Bronch={int((heldout.metadata[LABEL_COLUMN] == 'Bronch').sum())}, "
        f"PID={int((heldout.metadata[LABEL_COLUMN] == 'PID').sum())}."
    )
    print("[COMBINED] Applied log2(TPM + 1) before modelling.")

    return supplemental_dev, heldout


def combine_development_cohorts(
    legacy: CohortData,
    supplemental: CohortData,
) -> CohortData:
    """Append non-held-out combined-expression samples to development."""
    legacy_keys = {participant_key(sample): sample for sample in legacy.sample_ids}
    supplemental_keys = {
        participant_key(sample): sample for sample in supplemental.sample_ids
    }
    overlap = sorted(set(legacy_keys).intersection(supplemental_keys))
    if overlap:
        preview = [
            (legacy_keys[key], supplemental_keys[key]) for key in overlap[:10]
        ]
        raise ValueError(
            "Participant overlap between legacy and supplemental development "
            f"cohorts ({len(overlap)}): {preview}."
        )

    if list(legacy.expression.columns) != list(supplemental.expression.columns):
        raise ValueError(
            "Legacy and supplemental development matrices do not have the same "
            "locked-gene column order."
        )

    expression = pd.concat(
        [legacy.expression, supplemental.expression], axis=0, verify_integrity=True
    )
    metadata = pd.concat(
        [legacy.metadata, supplemental.metadata], axis=0, sort=False,
        verify_integrity=True,
    )
    metadata = metadata.loc[expression.index]
    y = map_binary_outcome(metadata[LABEL_COLUMN])

    print(
        f"[DEVELOPMENT COMBINED] legacy={len(legacy.y)}; "
        f"supplemental={len(supplemental.y)}; total={len(y)}."
    )
    print(
        f"[DEVELOPMENT COMBINED] PID={int(y.sum())}; "
        f"non-PID={int((y == 0).sum())}."
    )

    return CohortData(
        expression=expression,
        metadata=metadata,
        y=y,
        sample_ids=expression.index.to_numpy(),
        split_strata=make_split_strata(metadata, y),
    )

def validate_locked_inputs(dev: CohortData, test: CohortData) -> pd.DataFrame:
    """Check gene availability and development/held-out independence.

    The same sample ID in both cohorts is always an error. A participant who
    has different sample IDs in the two cohorts (a repeat sample, identified
    through PARTICIPANT_ALIASES) is reported in the returned table so that the
    held-out sensitivity analyses can be run and the overlap disclosed.
    """
    dev_keys = {participant_key(sample): sample for sample in dev.sample_ids}
    test_keys = {participant_key(sample): sample for sample in test.sample_ids}
    overlap_keys = sorted(set(dev_keys).intersection(test_keys))
    if overlap_keys:
        preview = [
            (dev_keys[key], test_keys[key]) for key in overlap_keys[:10]
        ]
        raise ValueError(
            f"Development/held-out overlap detected ({len(overlap_keys)} participants): "
            f"{preview}."
        )

    needed = sorted(set().union(*FEATURE_SETS.values()))
    for cohort_name, cohort in [("development", dev), ("held-out", test)]:
        missing = sorted(set(needed) - set(cohort.expression.columns))
        if missing:
            raise KeyError(
                f"{cohort_name} data are missing {len(missing)} locked genes. "
                f"First missing genes: {missing[:10]}"
            )

    # Report alias targets that cannot be found, because a first-sample ID
    # written differently from the expression file would hide a repeat sample.
    all_keys = set(dev_keys) | set(test_keys)
    for repeat, first in PARTICIPANT_ALIASES.items():
        repeat_present = participant_key(repeat) in all_keys
        first_present = participant_key(first) in all_keys
        if repeat_present and not first_present:
            print(
                f"[REPEAT SAMPLES] {repeat} is analysed but its first sample "
                f"{first} was not found in the expression data. Confirm that "
                "the ID is written as it appears in the expression file."
            )

    dev_groups = participant_groups(dev.sample_ids)
    test_groups = participant_groups(test.sample_ids)
    rows: list[dict[str, Any]] = []

    for group in sorted(set(dev_groups).intersection(set(test_groups))):
        rows.append(
            {
                "participant_group": group,
                "overlap_type": "development_and_heldout",
                "development_samples": ";".join(
                    map(str, dev.sample_ids[dev_groups == group])
                ),
                "heldout_samples": ";".join(
                    map(str, test.sample_ids[test_groups == group])
                ),
            }
        )
    for cohort_name, cohort, groups in [
        ("development", dev, dev_groups),
        ("heldout", test, test_groups),
    ]:
        counts = pd.Series(groups).value_counts()
        for group in counts[counts > 1].index:
            members = ";".join(map(str, cohort.sample_ids[groups == group]))
            rows.append(
                {
                    "participant_group": group,
                    "overlap_type": f"repeat_within_{cohort_name}",
                    "development_samples": members if cohort_name == "development" else "",
                    "heldout_samples": members if cohort_name == "heldout" else "",
                }
            )

    report = pd.DataFrame(
        rows,
        columns=[
            "participant_group",
            "overlap_type",
            "development_samples",
            "heldout_samples",
        ],
    )
    n_cross = int((report["overlap_type"] == "development_and_heldout").sum())
    n_within_dev = int((report["overlap_type"] == "repeat_within_development").sum())
    if n_cross:
        print(
            f"[REPEAT SAMPLES] {n_cross} held-out participant(s) also contributed "
            "a development sample. The held-out cohort is therefore not fully "
            "independent at the participant level; see the sensitivity analyses."
        )
    if n_within_dev:
        print(
            f"[REPEAT SAMPLES] {n_within_dev} development participant(s) have more "
            f"than one sample; REPEAT_SAMPLE_POLICY={REPEAT_SAMPLE_POLICY!r}."
        )
    if not len(report):
        print("[REPEAT SAMPLES] No repeat participants detected.")
    return report


def make_pipeline() -> tuple[ImbPipeline, dict[str, list[Any]]]:
    steps: list[tuple[str, Any]] = [("scale", StandardScaler())]
    if USE_SMOTE:
        steps.append(
            (
                "smote",
                SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=RANDOM_STATE),
            )
        )
    steps.append(
        (
            "lr",
            LogisticRegression(
                solver="liblinear",
                max_iter=10000,
                random_state=RANDOM_STATE,
            ),
        )
    )
    pipeline = ImbPipeline(steps)
    param_grid = {"lr__C": C_GRID, "lr__penalty": ["l1", "l2"]}
    return pipeline, param_grid


def safe_n_splits(y_or_strata: np.ndarray, requested: int) -> int:
    counts = pd.Series(y_or_strata).value_counts()
    n = min(requested, int(counts.min()))
    if n < 2:
        raise ValueError("Not enough samples per stratum for cross-validation.")
    return n


def inner_splits_for_training(
    y_train: np.ndarray,
    strata_train: np.ndarray,
    seed: int,
    groups_train: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    # Use the richer clinical strata when possible; otherwise stratify by binary label.
    candidate = strata_train
    candidate_counts = pd.Series(candidate).value_counts()
    if len(candidate_counts) < 2 or int(candidate_counts.min()) < 2:
        candidate = y_train
    n_splits = safe_n_splits(candidate, INNER_FOLDS)
    return stratified_participant_splits(candidate, groups_train, n_splits, seed)


def fit_tuned_calibrated_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    strata_train: np.ndarray,
    seed: int,
    groups_train: np.ndarray | None = None,
) -> tuple[CalibratedClassifierCV, dict[str, Any], float]:
    pipeline, param_grid = make_pipeline()
    inner_cv = inner_splits_for_training(y_train, strata_train, seed, groups_train)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=TUNING_METRIC,
        cv=inner_cv,
        refit=True,
        n_jobs=N_JOBS,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(X_train, y_train)

    calibration_folds = safe_n_splits(y_train, CALIBRATION_FOLDS)
    calibrated = CalibratedClassifierCV(
        estimator=clone(search.best_estimator_),
        method="sigmoid",
        cv=stratified_participant_splits(
            y_train, groups_train, calibration_folds, seed + 1000
        ),
        ensemble=True,
    )
    calibrated.fit(X_train, y_train)
    return calibrated, search.best_params_, float(search.best_score_)


def calibration_slope_intercept(
    y_true: np.ndarray,
    probability: np.ndarray,
) -> tuple[float, float]:
    """Logistic recalibration of the predicted probability.

    slope: coefficient of logit(p) in y ~ a + b * logit(p); 1 is ideal, <1
           indicates predictions that are too extreme.
    intercept: calibration-in-the-large, the intercept of y ~ a + offset(logit(p));
           0 is ideal, >0 indicates systematic under-prediction.
    Returns NaN where the estimate does not exist (e.g. complete separation).
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    if len(np.unique(y)) < 2:
        return np.nan, np.nan

    design = np.column_stack([np.ones_like(lp), lp])
    beta = np.zeros(2)
    slope = np.nan
    for _ in range(100):
        eta = np.clip(design @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        weight = mu * (1 - mu)
        hessian = design.T @ (design * weight[:, None])
        try:
            step = np.linalg.solve(hessian, design.T @ (y - mu))
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if not np.all(np.isfinite(beta)) or np.max(np.abs(beta)) > 50:
            break
        if np.max(np.abs(step)) < 1e-8:
            slope = float(beta[1])
            break

    intercept = np.nan
    a = 0.0
    for _ in range(100):
        mu = 1.0 / (1.0 + np.exp(-np.clip(a + lp, -30, 30)))
        denominator = float(np.sum(mu * (1 - mu)))
        if denominator <= 0:
            break
        step = float(np.sum(y - mu)) / denominator
        a += step
        if abs(a) > 50:
            break
        if abs(step) < 1e-8:
            intercept = float(a)
            break
    return slope, intercept


def metric_values(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    calibration_slope, calibration_intercept = calibration_slope_intercept(
        y_true, probability
    )

    return {
        "n": float(len(y_true)),
        "pid_n": float(np.sum(y_true == 1)),
        "non_pid_n": float(np.sum(y_true == 0)),
        "accuracy": accuracy_score(y_true, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_true, prediction),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision_ppv": precision_score(y_true, prediction, zero_division=0),
        "npv": npv,
        "f1": f1_score(y_true, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability),
        "average_precision": average_precision_score(y_true, probability),
        "mcc": matthews_corrcoef(y_true, prediction),
        "cohen_kappa": cohen_kappa_score(y_true, prediction),
        "brier_score": brier_score_loss(y_true, probability),
        "calibration_slope": calibration_slope,
        "calibration_intercept": calibration_intercept,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def bootstrap_intervals(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    n_bootstrap: int | None = None,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Class-stratified percentile bootstrap CIs."""
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if n_bootstrap is None:
        n_bootstrap = N_BOOTSTRAP
    rng = np.random.default_rng(seed)
    idx0 = np.flatnonzero(y_true == 0)
    idx1 = np.flatnonzero(y_true == 1)

    observed = metric_values(y_true, probability, threshold)
    samples: dict[str, list[float]] = {key: [] for key in observed}

    for _ in range(n_bootstrap):
        draw0 = rng.choice(idx0, size=len(idx0), replace=True)
        draw1 = rng.choice(idx1, size=len(idx1), replace=True)
        draw = np.concatenate([draw0, draw1])
        rng.shuffle(draw)
        values = metric_values(y_true[draw], probability[draw], threshold)
        for key, value in values.items():
            if np.isfinite(value):
                samples[key].append(float(value))

    rows = []
    for metric, estimate in observed.items():
        vals = np.asarray(samples[metric], dtype=float)
        if metric in {"n", "pid_n", "non_pid_n", "tn", "fp", "fn", "tp"}:
            low = high = np.nan
        else:
            low, high = np.quantile(vals, [0.025, 0.975]) if len(vals) else (np.nan, np.nan)
        rows.append(
            {
                "metric": metric,
                "estimate": float(estimate),
                "ci_2.5": float(low) if np.isfinite(low) else np.nan,
                "ci_97.5": float(high) if np.isfinite(high) else np.nan,
            }
        )
    return pd.DataFrame(rows)



# %% Exploratory development-only LASSO feature selection
class TopVarianceSelector(BaseEstimator, TransformerMixin):
    """Fold-local variance prefilter with optional always-included features.

    The selector is fitted inside each inner and outer CV training split, so no
    validation labels or held-out samples influence the candidate gene set.
    """

    def __init__(
        self,
        max_features: int | None = 5000,
        always_include_indices: tuple[int, ...] = (),
    ) -> None:
        self.max_features = max_features
        self.always_include_indices = always_include_indices

    def fit(self, X: Any, y: Any = None) -> "TopVarianceSelector":
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("TopVarianceSelector expects a two-dimensional matrix.")

        variances = np.var(values, axis=0)
        eligible = np.isfinite(variances) & (variances > 0)
        eligible_indices = np.flatnonzero(eligible)

        if self.max_features is None or len(eligible_indices) <= self.max_features:
            selected = eligible_indices
        else:
            ranked = eligible_indices[
                np.argsort(variances[eligible_indices], kind="stable")
            ]
            selected = ranked[-int(self.max_features):]

        always = np.asarray(self.always_include_indices, dtype=int)
        always = always[(always >= 0) & (always < values.shape[1])]
        always = always[eligible[always]] if len(always) else always
        selected = np.unique(np.concatenate([selected, always])).astype(int)

        if len(selected) == 0:
            raise ValueError("No non-zero-variance genes remained in this CV fold.")

        self.n_features_in_ = values.shape[1]
        self.variances_ = variances
        self.support_mask_ = np.zeros(values.shape[1], dtype=bool)
        self.support_mask_[selected] = True
        return self

    def transform(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        return values[:, self.support_mask_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        if indices:
            return np.flatnonzero(self.support_mask_)
        return self.support_mask_.copy()


def _extract_symbol_map(raw: pd.DataFrame) -> dict[str, str]:
    """Extract Ensembl-to-symbol mappings when a Symbol column is available."""
    symbol_columns = [
        column for column in raw.columns
        if str(column).strip().lower()
        in {"symbol", "gene_symbol", "gene symbol", "gene name"}
    ]
    if not symbol_columns:
        return {}

    gene_ids = strip_ensembl_versions(raw.index)
    symbols = raw[symbol_columns[0]].astype(str).str.strip()
    mapping: dict[str, str] = {}
    for gene_id, symbol in zip(gene_ids, symbols):
        if gene_id not in mapping and symbol and symbol.lower() not in {"nan", "none"}:
            mapping[str(gene_id)] = symbol
    return mapping


def load_full_expression_for_samples(
    expression_path: Path,
    sample_ids: Iterable[Any],
    cohort_name: str,
    raw_tpm: bool,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load a full transcriptome matrix for specified development samples only."""
    if not expression_path.exists():
        raise FileNotFoundError(f"{cohort_name} expression file not found: {expression_path}")

    raw = pd.read_csv(expression_path, index_col=0)
    symbol_map = _extract_symbol_map(raw)
    raw.index = strip_ensembl_versions(raw.index)

    annotation_columns = [
        column for column in raw.columns
        if str(column).strip().lower()
        in {"symbol", "gene_symbol", "gene symbol", "gene name"}
    ]
    if annotation_columns:
        raw = raw.drop(columns=annotation_columns)

    raw.columns = raw.columns.astype(str).str.strip()
    requested = [str(sample_id).strip() for sample_id in sample_ids]
    missing_samples = sorted(set(requested) - set(raw.columns))
    if missing_samples:
        raise KeyError(
            f"{cohort_name} full-expression file is missing {len(missing_samples)} "
            f"requested development samples: {missing_samples[:10]}"
        )

    # Subset to development samples before any gene filtering, duplicate handling,
    # or variance calculations. Held-out expression therefore cannot influence the
    # exploratory feature-selection universe.
    data = raw.loc[:, requested].copy()
    data = data.apply(pd.to_numeric, errors="coerce")

    missing_mask = data.isna().any(axis=1)
    if missing_mask.any():
        print(
            f"[LASSO QC] {cohort_name}: dropping {int(missing_mask.sum())} genes "
            "with a missing/non-numeric value in the development samples."
        )
        data = data.loc[~missing_mask]

    if data.index.duplicated().any():
        duplicate_count = int(data.index.duplicated(keep=False).sum())
        row_sums = data.sum(axis=1)
        order = np.argsort(-row_sums.to_numpy(), kind="stable")
        data = data.iloc[order]
        data = data.loc[~data.index.duplicated(keep="first")]
        print(
            f"[LASSO QC] {cohort_name}: resolved {duplicate_count} duplicate "
            "Ensembl rows using the existing largest-total-expression rule."
        )

    if raw_tpm:
        if (data < 0).any().any():
            raise ValueError(f"{cohort_name} contains negative TPM values.")
        data = np.log2(data + 1.0)

    return data.T.astype(float), symbol_map


def load_full_development_transcriptome(
    legacy_sample_ids: Iterable[Any],
    supplemental_sample_ids: Iterable[Any],
    final_sample_order: Iterable[Any],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build the whole-transcriptome development matrix, excluding held-out data."""
    legacy_full, legacy_symbols = load_full_expression_for_samples(
        DEVELOPMENT_EXPRESSION_CSV,
        legacy_sample_ids,
        cohort_name="legacy development",
        raw_tpm=False,
    )
    supplemental_full, combined_symbols = load_full_expression_for_samples(
        COMBINED_EXPRESSION_CSV,
        supplemental_sample_ids,
        cohort_name="supplemental development",
        raw_tpm=True,
    )

    common_genes = legacy_full.columns.intersection(
        supplemental_full.columns, sort=False
    )
    if len(common_genes) == 0:
        raise ValueError(
            "No common genes were found between legacy and supplemental "
            "development expression matrices."
        )

    legacy_only = legacy_full.columns.difference(common_genes)
    supplemental_only = supplemental_full.columns.difference(common_genes)
    print(
        f"[LASSO MATRIX] legacy genes={legacy_full.shape[1]}; "
        f"supplemental genes={supplemental_full.shape[1]}; "
        f"common genes={len(common_genes)}."
    )
    if len(legacy_only) or len(supplemental_only):
        print(
            f"[LASSO MATRIX] genes omitted because they were not shared: "
            f"legacy-only={len(legacy_only)}, supplemental-only={len(supplemental_only)}."
        )

    full = pd.concat(
        [legacy_full.loc[:, common_genes], supplemental_full.loc[:, common_genes]],
        axis=0,
        verify_integrity=True,
    )
    order = [str(sample_id).strip() for sample_id in final_sample_order]
    full = full.loc[order]

    if full.isna().any().any():
        raise ValueError("The assembled LASSO development matrix contains missing values.")

    symbol_map = dict(legacy_symbols)
    symbol_map.update(combined_symbols)

    locked_union = set().union(*FEATURE_SETS.values())
    unavailable_locked = sorted(locked_union - set(full.columns))
    if unavailable_locked:
        print(
            f"[LASSO WARNING] {len(unavailable_locked)} locked genes are not in the "
            f"common full-transcriptome matrix: {unavailable_locked[:10]}"
        )

    print(
        f"[LASSO MATRIX] final development matrix: samples={full.shape[0]}, "
        f"genes={full.shape[1]}. Held-out samples were not loaded into this matrix."
    )
    return full, symbol_map


def make_lasso_pipeline(gene_ids: pd.Index) -> tuple[ImbPipeline, dict[str, list[float]]]:
    locked_union = set().union(*FEATURE_SETS.values())
    always_include = (
        tuple(
            index for index, gene_id in enumerate(gene_ids)
            if gene_id in locked_union
        )
        if LASSO_ALWAYS_INCLUDE_LOCKED_GENES
        else ()
    )
    pipeline = ImbPipeline(
        [
            (
                "variance_prefilter",
                TopVarianceSelector(
                    max_features=LASSO_MAX_CANDIDATE_GENES,
                    always_include_indices=always_include,
                ),
            ),
            ("scale", StandardScaler()),
            (
                "lasso",
                LogisticRegression(
                    penalty="l1",
                    solver="liblinear",
                    class_weight=LASSO_CLASS_WEIGHT,
                    max_iter=LASSO_MAX_ITER,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return pipeline, {"lasso__C": LASSO_C_GRID}


def _selected_genes_from_lasso(
    fitted_pipeline: ImbPipeline,
    original_gene_ids: pd.Index,
) -> pd.DataFrame:
    selector = fitted_pipeline.named_steps["variance_prefilter"]
    candidate_gene_ids = np.asarray(original_gene_ids)[selector.get_support()]
    coefficients = fitted_pipeline.named_steps["lasso"].coef_.ravel()
    if len(candidate_gene_ids) != len(coefficients):
        raise RuntimeError("LASSO coefficient and candidate-gene lengths do not match.")

    selected = np.abs(coefficients) > LASSO_COEFFICIENT_TOLERANCE
    return pd.DataFrame(
        {
            "gene_id": candidate_gene_ids[selected],
            "coefficient": coefficients[selected],
            "absolute_coefficient": np.abs(coefficients[selected]),
        }
    ).sort_values("absolute_coefficient", ascending=False, ignore_index=True)


def _add_locked_set_flags(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for feature_name, genes in FEATURE_SETS.items():
        result[f"in_locked_{feature_name}"] = result["gene_id"].isin(set(genes))
    locked_columns = [f"in_locked_{name}" for name in FEATURE_SETS]
    result["in_any_locked_set"] = result[locked_columns].any(axis=1)
    return result


def nested_lasso_feature_selection(
    dev: CohortData,
    full_expression: pd.DataFrame,
    symbol_map: dict[str, str],
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame,
    pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Run nested development-only LASSO and quantify feature stability/overlap."""
    if list(full_expression.index) != list(dev.sample_ids):
        raise ValueError(
            "Full-transcriptome development matrix is not aligned to the model cohort."
        )

    n = len(dev.y)
    probabilities = np.full(n, np.nan, dtype=float)
    fold_numbers = np.full(n, -1, dtype=int)
    selection_rows: list[pd.DataFrame] = []
    tuning_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []

    n_outer = safe_n_splits(dev.split_strata, OUTER_FOLDS)
    dev_groups = participant_groups(dev.sample_ids)
    outer_splits = stratified_participant_splits(
        dev.split_strata, dev_groups, n_outer, RANDOM_STATE
    )

    for fold, (train_idx, valid_idx) in enumerate(outer_splits, start=1):
        print(f"[LASSO] Outer fold {fold}/{n_outer}")
        X_train = full_expression.iloc[train_idx]
        X_valid = full_expression.iloc[valid_idx]
        y_train = dev.y[train_idx]
        strata_train = dev.split_strata[train_idx]

        pipeline, param_grid = make_lasso_pipeline(full_expression.columns)
        inner_cv = inner_splits_for_training(
            y_train,
            strata_train,
            seed=RANDOM_STATE + 2000 + fold,
            groups_train=dev_groups[train_idx],
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=TUNING_METRIC,
            cv=inner_cv,
            refit=True,
            n_jobs=LASSO_N_JOBS,
            return_train_score=False,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        probabilities[valid_idx] = search.best_estimator_.predict_proba(X_valid)[:, 1]
        fold_numbers[valid_idx] = fold

        selected = _selected_genes_from_lasso(
            search.best_estimator_, full_expression.columns
        )
        selected.insert(0, "outer_fold", fold)
        selected["symbol"] = selected["gene_id"].map(symbol_map).fillna("")
        selected = _add_locked_set_flags(selected)
        selection_rows.append(selected)

        candidate_n = int(
            search.best_estimator_.named_steps["variance_prefilter"]
            .get_support(indices=True)
            .size
        )
        tuning_rows.append(
            {
                "outer_fold": fold,
                "best_C": float(search.best_params_["lasso__C"]),
                "inner_best_roc_auc": float(search.best_score_),
                "candidate_gene_n": candidate_n,
                "selected_gene_n": len(selected),
                "train_n": len(train_idx),
                "validation_n": len(valid_idx),
            }
        )

        selected_set = set(selected["gene_id"])
        for feature_name, genes in FEATURE_SETS.items():
            locked_set = set(genes)
            overlap_rows.append(
                {
                    "outer_fold": fold,
                    "locked_feature_set": feature_name,
                    "locked_gene_n": len(locked_set),
                    "lasso_selected_gene_n": len(selected_set),
                    "overlap_gene_n": len(selected_set & locked_set),
                    "percent_locked_set_recovered": (
                        100.0 * len(selected_set & locked_set) / len(locked_set)
                    ),
                    "percent_lasso_genes_in_locked_set": (
                        100.0 * len(selected_set & locked_set) / len(selected_set)
                        if selected_set else 0.0
                    ),
                    "overlap_genes": ";".join(sorted(selected_set & locked_set)),
                }
            )

        print(
            f"[LASSO] Fold {fold}: best C={search.best_params_['lasso__C']}; "
            f"candidate genes={candidate_n}; selected genes={len(selected)}; "
            f"selected in any locked set={int(selected['in_any_locked_set'].sum())}."
        )

    if np.isnan(probabilities).any() or (fold_numbers < 1).any():
        raise RuntimeError("Some development samples did not receive LASSO OOF predictions.")

    predictions = pd.DataFrame(
        {
            "sample_id": dev.sample_ids,
            "true_label": dev.y,
            "clinical_group": dev.metadata[LABEL_COLUMN].astype(str).to_numpy(),
            "outer_fold": fold_numbers,
            "lasso_probability": probabilities,
            "lasso_prediction": (probabilities >= LASSO_THRESHOLD).astype(int),
        }
    )
    for column in ["data_source", "series", "numeric_id"]:
        if column in dev.metadata.columns:
            predictions[column] = dev.metadata[column].to_numpy()

    fold_selections = (
        pd.concat(selection_rows, ignore_index=True)
        if selection_rows else
        pd.DataFrame(columns=["outer_fold", "gene_id", "coefficient"])
    )

    if len(fold_selections):
        stability = (
            fold_selections.groupby("gene_id", as_index=False)
            .agg(
                symbol=("symbol", "first"),
                selected_folds=("outer_fold", "nunique"),
                mean_coefficient=("coefficient", "mean"),
                median_coefficient=("coefficient", "median"),
                mean_absolute_coefficient=("absolute_coefficient", "mean"),
                median_absolute_coefficient=("absolute_coefficient", "median"),
                positive_fold_n=("coefficient", lambda x: int((x > 0).sum())),
                negative_fold_n=("coefficient", lambda x: int((x < 0).sum())),
            )
        )
        stability["selection_frequency"] = stability["selected_folds"] / n_outer
        stability["sign_consistency"] = (
            stability[["positive_fold_n", "negative_fold_n"]].max(axis=1)
            / stability["selected_folds"]
        )
        stability = _add_locked_set_flags(stability)
        stability = stability.sort_values(
            ["selection_frequency", "mean_absolute_coefficient"],
            ascending=[False, False],
            ignore_index=True,
        )
    else:
        stability = pd.DataFrame(
            columns=["gene_id", "symbol", "selected_folds", "selection_frequency"]
        )

    metrics = bootstrap_intervals(
        y_true=dev.y,
        probability=probabilities,
        threshold=LASSO_THRESHOLD,
        seed=RANDOM_STATE + 3000,
    )
    metrics.insert(0, "model", "exploratory_lasso")
    metrics.insert(0, "dataset", "development_nested_oof")

    return (
        predictions,
        fold_selections,
        stability,
        pd.DataFrame(tuning_rows),
        pd.DataFrame(overlap_rows),
        metrics,
    )


def fit_final_development_lasso(
    dev: CohortData,
    full_expression: pd.DataFrame,
    symbol_map: dict[str, str],
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, ImbPipeline]:
    """Fit one exploratory LASSO on all development samples; do not use held-out."""
    pipeline, param_grid = make_lasso_pipeline(full_expression.columns)
    inner_cv = inner_splits_for_training(
        dev.y,
        dev.split_strata,
        seed=RANDOM_STATE + 4000,
        groups_train=participant_groups(dev.sample_ids),
    )
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=TUNING_METRIC,
        cv=inner_cv,
        refit=True,
        n_jobs=LASSO_N_JOBS,
        return_train_score=False,
        error_score="raise",
    )
    search.fit(full_expression, dev.y)

    selected = _selected_genes_from_lasso(
        search.best_estimator_, full_expression.columns
    )
    selected["symbol"] = selected["gene_id"].map(symbol_map).fillna("")
    selected = _add_locked_set_flags(selected)
    selected.insert(0, "rank", np.arange(1, len(selected) + 1))

    summary = pd.DataFrame(
        [
            {
                "best_C": float(search.best_params_["lasso__C"]),
                "inner_best_roc_auc": float(search.best_score_),
                "candidate_gene_n": int(
                    search.best_estimator_.named_steps["variance_prefilter"]
                    .get_support(indices=True)
                    .size
                ),
                "selected_gene_n": len(selected),
                "selected_in_any_locked_set_n": int(
                    selected["in_any_locked_set"].sum()
                ),
                "development_n": len(dev.y),
            }
        ]
    )

    # The custom fold-local selector is intentionally not serialized. The full
    # selected-gene table, coefficients, tuning summary, and CV outputs are saved
    # as portable CSV files instead.
    return selected, summary, search.best_estimator_


def evaluate_development_lasso_on_heldout(
    fitted_lasso: ImbPipeline,
    development_gene_ids: pd.Index,
    test: CohortData,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the development-only LASSO model once to the held-out cohort."""
    heldout_full, _ = load_full_expression_for_samples(
        COMBINED_EXPRESSION_CSV,
        test.sample_ids,
        cohort_name="held-out",
        raw_tpm=True,
    )
    missing = development_gene_ids.difference(heldout_full.columns)
    if len(missing):
        raise KeyError(
            f"Held-out expression lacks {len(missing)} genes used by the "
            f"development LASSO matrix. First missing: {missing[:10].tolist()}"
        )
    heldout_full = heldout_full.loc[
        [str(sample).strip() for sample in test.sample_ids], development_gene_ids
    ]
    probability = fitted_lasso.predict_proba(heldout_full)[:, 1]
    predictions = pd.DataFrame(
        {
            "sample_id": test.sample_ids,
            "true_label": test.y,
            "clinical_group": test.metadata[LABEL_COLUMN].astype(str).to_numpy(),
            "lasso_probability": probability,
            "lasso_prediction": (probability >= LASSO_THRESHOLD).astype(int),
        }
    )
    metrics = bootstrap_intervals(
        y_true=test.y,
        probability=probability,
        threshold=LASSO_THRESHOLD,
        seed=RANDOM_STATE + 5000,
    )
    metrics.insert(0, "model", "exploratory_lasso")
    metrics.insert(0, "dataset", "heldout")
    return predictions, metrics


def paired_auc_difference(
    y_true: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    label_a: str,
    label_b: str,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Paired, class-stratified bootstrap of ROC-AUC(a) - ROC-AUC(b)."""
    y_true = np.asarray(y_true, dtype=int)
    a = np.asarray(probability_a, dtype=float)
    b = np.asarray(probability_b, dtype=float)
    rng = np.random.default_rng(seed)
    idx0 = np.flatnonzero(y_true == 0)
    idx1 = np.flatnonzero(y_true == 1)
    differences = np.empty(N_BOOTSTRAP)
    for draw_number in range(N_BOOTSTRAP):
        draw = np.concatenate(
            [
                rng.choice(idx0, size=len(idx0), replace=True),
                rng.choice(idx1, size=len(idx1), replace=True),
            ]
        )
        differences[draw_number] = roc_auc_score(y_true[draw], a[draw]) - roc_auc_score(
            y_true[draw], b[draw]
        )
    auc_a = roc_auc_score(y_true, a)
    auc_b = roc_auc_score(y_true, b)
    low, high = np.quantile(differences, [0.025, 0.975])
    return pd.DataFrame(
        [
            {
                "model_a": label_a,
                "model_b": label_b,
                "n": len(y_true),
                "roc_auc_a": auc_a,
                "roc_auc_b": auc_b,
                "difference_a_minus_b": auc_a - auc_b,
                "ci_2.5": float(low),
                "ci_97.5": float(high),
            }
        ]
    )


def plot_lasso_results(
    predictions: pd.DataFrame,
    stability: pd.DataFrame,
    output_dir: Path,
) -> None:
    y = predictions["true_label"].to_numpy(dtype=int)
    probability = predictions["lasso_probability"].to_numpy(dtype=float)
    fpr, tpr, _ = roc_curve(y, probability)
    auc = roc_auc_score(y, probability)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"Nested CV OOF (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title("Exploratory whole-transcriptome LASSO ROC")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "lasso_nested_oof_roc.png", dpi=300)
    plt.close()

    if len(stability):
        top = stability.head(30).copy().iloc[::-1]
        labels = top["symbol"].where(top["symbol"].ne(""), top["gene_id"])
        plt.figure(figsize=(9, 10))
        plt.barh(labels, top["selection_frequency"])
        plt.xlabel("Selection frequency across outer folds")
        plt.ylabel("Gene")
        plt.title("Most stable exploratory LASSO-selected genes")
        plt.xlim(0, 1.05)
        plt.tight_layout()
        plt.savefig(output_dir / "lasso_top30_selection_stability.png", dpi=300)
        plt.close()

def nested_oof_predictions(dev: CohortData) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(dev.y)
    probability_by_model = {
        model_name: np.full(n, np.nan, dtype=float) for model_name in FEATURE_SETS
    }
    fold_number = np.full(n, -1, dtype=int)
    tuning_rows: list[dict[str, Any]] = []

    n_outer = safe_n_splits(dev.split_strata, OUTER_FOLDS)
    dev_groups = participant_groups(dev.sample_ids)
    outer_splits = stratified_participant_splits(
        dev.split_strata, dev_groups, n_outer, RANDOM_STATE
    )

    for fold, (train_idx, valid_idx) in enumerate(outer_splits, start=1):
        print(f"[CV] Outer fold {fold}/{n_outer}")
        fold_number[valid_idx] = fold

        for feature_name, genes in FEATURE_SETS.items():
            X_train = dev.expression.iloc[train_idx].loc[:, genes]
            X_valid = dev.expression.iloc[valid_idx].loc[:, genes]
            y_train = dev.y[train_idx]
            strata_train = dev.split_strata[train_idx]

            model, best_params, best_score = fit_tuned_calibrated_model(
                X_train=X_train,
                y_train=y_train,
                strata_train=strata_train,
                seed=RANDOM_STATE + fold,
                groups_train=dev_groups[train_idx],
            )
            probability_by_model[feature_name][valid_idx] = model.predict_proba(X_valid)[:, 1]
            tuning_rows.append(
                {
                    "outer_fold": fold,
                    "feature_set": feature_name,
                    "inner_best_score": best_score,
                    "best_params": json.dumps(best_params, sort_keys=True),
                    "train_n": len(train_idx),
                    "validation_n": len(valid_idx),
                }
            )

    if any(np.isnan(values).any() for values in probability_by_model.values()):
        raise RuntimeError("Some development samples did not receive out-of-fold predictions.")

    predictions = pd.DataFrame(
        {
            "sample_id": dev.sample_ids,
            "true_label": dev.y,
            "outer_fold": fold_number,
            "clinical_group": dev.metadata[LABEL_COLUMN].astype(str).to_numpy(),
            "participant_group": dev_groups,
        }
    )
    for feature_name, values in probability_by_model.items():
        predictions[f"prob_{feature_name}"] = values
    predictions["ensemble_probability"] = np.mean(
        np.column_stack(list(probability_by_model.values())), axis=1
    )
    predictions["ensemble_prediction"] = (
        predictions["ensemble_probability"] >= LOCKED_THRESHOLD
    ).astype(int)

    # Copy optional metadata columns to make the file useful for clinical analyses.
    for column in [NCFB_COLUMN, BATCH_COLUMN, "data_source", "series", "numeric_id"]:
        if column and column in dev.metadata.columns:
            predictions[column] = dev.metadata[column].to_numpy()

    return predictions, pd.DataFrame(tuning_rows)


def final_model_coefficients(
    model: CalibratedClassifierCV,
    genes: list[str],
    feature_name: str,
) -> pd.DataFrame:
    """Mean standardised logistic coefficient across the calibration-fold fits."""
    coefficient_rows = []
    for calibrated in model.calibrated_classifiers_:
        fitted = calibrated.estimator
        coefficient_rows.append(fitted.named_steps["lr"].coef_.ravel())
    coefficients = np.vstack(coefficient_rows)
    return pd.DataFrame(
        {
            "feature_set": feature_name,
            "gene_id": genes,
            "mean_standardised_coefficient": coefficients.mean(axis=0),
            "min_standardised_coefficient": coefficients.min(axis=0),
            "max_standardised_coefficient": coefficients.max(axis=0),
            "nonzero_in_n_fits": (np.abs(coefficients) > 0).sum(axis=0),
            "n_fits": coefficients.shape[0],
        }
    )


def fit_final_and_predict_test(
    dev: CohortData,
    test: CohortData,
    output_dir: Path,
    save_models: bool = True,
    label: str = "all development samples",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    test_groups = participant_groups(test.sample_ids)
    dev_groups = participant_groups(dev.sample_ids)
    test_predictions = pd.DataFrame(
        {
            "sample_id": test.sample_ids,
            "true_label": test.y,
            "clinical_group": test.metadata[LABEL_COLUMN].astype(str).to_numpy(),
            "participant_group": test_groups,
            "repeat_of_development_participant": np.isin(
                test_groups, participant_groups(DEVELOPMENT_SAMPLE_IDS_FOR_OVERLAP)
            ),
        }
    )
    final_rows: list[dict[str, Any]] = []
    coefficient_blocks: list[pd.DataFrame] = []
    model_dir = output_dir / "model_artifacts"
    if save_models:
        model_dir.mkdir(parents=True, exist_ok=True)

    for feature_name, genes in FEATURE_SETS.items():
        print(f"[FINAL] Fitting {feature_name} on {label}")
        model, best_params, best_score = fit_tuned_calibrated_model(
            X_train=dev.expression.loc[:, genes],
            y_train=dev.y,
            strata_train=dev.split_strata,
            seed=RANDOM_STATE + 500,
            groups_train=dev_groups,
        )
        probability = model.predict_proba(test.expression.loc[:, genes])[:, 1]
        test_predictions[f"prob_{feature_name}"] = probability
        coefficient_blocks.append(final_model_coefficients(model, genes, feature_name))
        if save_models:
            joblib.dump(model, model_dir / f"primdx_{feature_name}_calibrated.joblib")
            (model_dir / f"primdx_{feature_name}_genes.txt").write_text(
                "\n".join(genes) + "\n", encoding="utf-8"
            )
        final_rows.append(
            {
                "feature_set": feature_name,
                "inner_best_score": best_score,
                "best_params": json.dumps(best_params, sort_keys=True),
                "development_n": len(dev.y),
            }
        )

    prob_cols = [f"prob_{name}" for name in FEATURE_SETS]
    test_predictions["ensemble_probability"] = test_predictions[prob_cols].mean(axis=1)
    test_predictions["ensemble_prediction"] = (
        test_predictions["ensemble_probability"] >= LOCKED_THRESHOLD
    ).astype(int)

    for column in [NCFB_COLUMN, BATCH_COLUMN, "data_source", "series", "numeric_id"]:
        if column and column in test.metadata.columns:
            test_predictions[column] = test.metadata[column].to_numpy()

    return (
        test_predictions,
        pd.DataFrame(final_rows),
        pd.concat(coefficient_blocks, ignore_index=True),
    )


def locked_feature_table(symbol_map: dict[str, str]) -> pd.DataFrame:
    """One row per unique locked transcript with component-model membership."""
    genes = sorted(set().union(*FEATURE_SETS.values()))
    table = pd.DataFrame({"gene_id": genes})
    table["symbol"] = table["gene_id"].map(symbol_map).fillna("")
    for feature_name, members in FEATURE_SETS.items():
        table[f"in_{feature_name}"] = table["gene_id"].isin(set(members))
    membership_columns = [f"in_{name}" for name in FEATURE_SETS]
    table["n_component_models"] = table[membership_columns].sum(axis=1)
    return table.sort_values(
        ["n_component_models", "gene_id"], ascending=[False, True], ignore_index=True
    )


def read_symbol_map(expression_path: Path) -> dict[str, str]:
    """Read only the gene-ID and symbol columns of an expression CSV."""
    try:
        header = pd.read_csv(expression_path, index_col=0, nrows=0)
    except Exception:  # pragma: no cover - symbols are optional
        return {}
    symbol_columns = [
        column for column in header.columns
        if str(column).strip().lower()
        in {"symbol", "gene_symbol", "gene symbol", "gene name"}
    ]
    if not symbol_columns:
        return {}
    raw = pd.read_csv(
        expression_path, index_col=0, usecols=[0, header.columns.get_loc(symbol_columns[0]) + 1]
    )
    return _extract_symbol_map(raw)


def add_metric_block(
    blocks: list[pd.DataFrame],
    dataset: str,
    model: str,
    y_true: np.ndarray,
    probability: np.ndarray,
    seed: int,
    subgroup: str = "all",
) -> None:
    result = bootstrap_intervals(
        y_true=y_true,
        probability=probability,
        threshold=LOCKED_THRESHOLD,
        seed=seed,
    )
    result.insert(0, "subgroup", subgroup)
    result.insert(0, "model", model)
    result.insert(0, "dataset", dataset)
    blocks.append(result)


def compile_metrics(
    oof: pd.DataFrame,
    test: pd.DataFrame,
    extra_ensemble_frames: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    blocks: list[pd.DataFrame] = []

    # Sensitivity-analysis datasets: ensemble only, same locked threshold.
    for dataset_name, frame in (extra_ensemble_frames or {}).items():
        if frame["true_label"].nunique() < 2:
            print(
                f"[WARNING] {dataset_name}: metrics not calculated because only "
                "one outcome class is present."
            )
            continue
        add_metric_block(
            blocks,
            dataset=dataset_name,
            model="ensemble",
            y_true=frame["true_label"].to_numpy(dtype=int),
            probability=frame["ensemble_probability"].to_numpy(),
            seed=RANDOM_STATE + 7000 + len(blocks),
        )
    extra_blocks, blocks = blocks, []

    for dataset_name, frame in [("development_nested_oof", oof), ("heldout", test)]:
        y = frame["true_label"].to_numpy(dtype=int)
        for feature_name in FEATURE_SETS:
            add_metric_block(
                blocks,
                dataset=dataset_name,
                model=feature_name,
                y_true=y,
                probability=frame[f"prob_{feature_name}"].to_numpy(),
                seed=RANDOM_STATE + len(blocks),
            )
        add_metric_block(
            blocks,
            dataset=dataset_name,
            model="ensemble",
            y_true=y,
            probability=frame["ensemble_probability"].to_numpy(),
            seed=RANDOM_STATE + len(blocks),
        )

    # Optional held-out NCFB subgroup. Include all NCFB participants, whether PID or non-PID.
    if NCFB_COLUMN and NCFB_COLUMN in test.columns:
        raw = test[NCFB_COLUMN]
        ncfb_mask = raw.astype(str).str.strip().str.lower().isin(
            {"1", "true", "yes", "y", "ncfb", "present"}
        )
        subgroup = test.loc[ncfb_mask]
        if len(subgroup) >= 2 and subgroup["true_label"].nunique() == 2:
            add_metric_block(
                blocks,
                dataset="heldout",
                model="ensemble",
                y_true=subgroup["true_label"].to_numpy(dtype=int),
                probability=subgroup["ensemble_probability"].to_numpy(),
                seed=RANDOM_STATE + 999,
                subgroup="NCFB",
            )
        else:
            print(
                "[WARNING] NCFB subgroup metrics not calculated: subgroup must contain "
                "both PID and non-PID participants."
            )

    return pd.concat(blocks + extra_blocks, ignore_index=True)


def plot_roc_and_pr(oof: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(7, 6))
    for label, frame in [("Nested CV OOF", oof), ("Held-out", test)]:
        y = frame["true_label"].to_numpy(dtype=int)
        p = frame["ensemble_probability"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        plt.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False-positive rate")
    plt.ylabel("True-positive rate")
    plt.title("PrimDx ensemble ROC curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curves_ensemble.png", dpi=300)
    plt.close()

    plt.figure(figsize=(7, 6))
    for label, frame in [("Nested CV OOF", oof), ("Held-out", test)]:
        y = frame["true_label"].to_numpy(dtype=int)
        p = frame["ensemble_probability"].to_numpy(dtype=float)
        precision, recall, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        plt.plot(recall, precision, linewidth=2, label=f"{label} (AP={ap:.3f})")
    plt.xlabel("Recall (sensitivity)")
    plt.ylabel("Precision (PPV)")
    plt.title("PrimDx ensemble precision-recall curves")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curves_ensemble.png", dpi=300)
    plt.close()


def plot_confusion_matrices(oof: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> None:
    for label, frame, filename in [
        ("Development nested CV out-of-fold", oof, "confusion_matrix_oof.png"),
        ("Held-out evaluation", test, "confusion_matrix_heldout.png"),
    ]:
        y = frame["true_label"].to_numpy(dtype=int)
        pred = (frame["ensemble_probability"].to_numpy() >= LOCKED_THRESHOLD).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.5, 5))
        image = ax.imshow(cm)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16)
        ax.set_xticks([0, 1], labels=["non-PID", "PID"])
        ax.set_yticks([0, 1], labels=["non-PID", "PID"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed")
        ax.set_title(f"{label}\nThreshold={LOCKED_THRESHOLD:.2f}")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=300)
        plt.close(fig)


def plot_calibration(oof: pd.DataFrame, test: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(7, 6))
    for label, frame in [("Nested CV OOF", oof), ("Held-out", test)]:
        y = frame["true_label"].to_numpy(dtype=int)
        p = frame["ensemble_probability"].to_numpy(dtype=float)
        n_bins = min(8, max(3, len(frame) // 10))
        observed, predicted = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        plt.plot(predicted, observed, marker="o", linewidth=2, label=label)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed PID proportion")
    plt.title("PrimDx ensemble calibration")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "calibration_ensemble.png", dpi=300)
    plt.close()


def save_environment(output_dir: Path) -> None:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "imbalanced_learn": imblearn.__version__,
        "locked_threshold": LOCKED_THRESHOLD,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "calibration_folds": CALIBRATION_FOLDS,
        "use_smote": USE_SMOTE,
        "smote_k_neighbors": SMOTE_K_NEIGHBORS if USE_SMOTE else None,
        "tuning_metric": TUNING_METRIC,
        "random_state": RANDOM_STATE,
        "n_jobs": N_JOBS,
        "feature_set_sizes": {name: len(genes) for name, genes in FEATURE_SETS.items()},
        "combined_expression_file": str(COMBINED_EXPRESSION_CSV),
        "combined_label_rule": "500=Healthy; 600=Bronch; 700=PID",
        "heldout_numeric_ids": sorted(HELDOUT_NUMERIC_IDS),
        "excluded_combined_numeric_ids": sorted(EXCLUDE_COMBINED_NUMERIC_IDS),
        "repeat_sample_policy": REPEAT_SAMPLE_POLICY,
        "participant_aliases": PARTICIPANT_ALIASES,
        "run_strict_independence_sensitivity": RUN_STRICT_INDEPENDENCE_SENSITIVITY,
        "unique_locked_transcripts": len(set().union(*FEATURE_SETS.values())),
        "feature_set_names": list(FEATURE_SETS),
        "lasso_evaluate_heldout": LASSO_EVALUATE_HELDOUT,
        "run_exploratory_lasso": RUN_EXPLORATORY_LASSO,
        "lasso_C_grid": LASSO_C_GRID,
        "lasso_max_candidate_genes": LASSO_MAX_CANDIDATE_GENES,
        "lasso_always_include_locked_genes": LASSO_ALWAYS_INCLUDE_LOCKED_GENES,
        "lasso_threshold": LASSO_THRESHOLD,
        "lasso_class_weight": LASSO_CLASS_WEIGHT,
        "lasso_n_jobs": LASSO_N_JOBS,
    }
    (output_dir / "analysis_environment.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )


def main() -> None:
    require_feature_sets()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading legacy development cohort...")
    legacy_dev = load_development_cohort(
        DEVELOPMENT_EXPRESSION_CSV,
        DEVELOPMENT_METADATA_CSV,
    )

    print("Loading and splitting combined_expression.csv...")
    supplemental_dev, test = load_and_split_combined_expression(
        COMBINED_EXPRESSION_CSV
    )
    dev = combine_development_cohorts(legacy_dev, supplemental_dev)
    repeat_report = validate_locked_inputs(dev, test)
    repeat_report.to_csv(OUTPUT_DIR / "repeat_participants_report.csv", index=False)

    global DEVELOPMENT_SAMPLE_IDS_FOR_OVERLAP
    DEVELOPMENT_SAMPLE_IDS_FOR_OVERLAP = list(dev.sample_ids)

    locked_feature_table(read_symbol_map(COMBINED_EXPRESSION_CSV)).to_csv(
        OUTPUT_DIR / "locked_feature_sets.csv", index=False
    )

    print(
        f"Development: n={len(dev.y)} "
        f"(PID={int(dev.y.sum())}, non-PID={int((dev.y == 0).sum())})\n"
        f"Held-out: n={len(test.y)} "
        f"(PID={int(test.y.sum())}, non-PID={int((test.y == 0).sum())})\n"
        f"Total analysed: n={len(dev.y) + len(test.y)}"
    )

    oof, fold_tuning = nested_oof_predictions(dev)
    test_predictions, final_tuning, final_coefficients = fit_final_and_predict_test(
        dev, test, OUTPUT_DIR
    )
    final_coefficients.to_csv(
        OUTPUT_DIR / "final_model_standardised_coefficients.csv", index=False
    )

    # Held-out sensitivity analyses for participant-level independence.
    extra_frames: dict[str, pd.DataFrame] = {}
    dev_groups = participant_groups(dev.sample_ids)
    test_groups = participant_groups(test.sample_ids)
    shared_groups = set(dev_groups).intersection(set(test_groups))
    if shared_groups and RUN_STRICT_INDEPENDENCE_SENSITIVITY:
        # (A) Locked model, held-out participants with no development sample.
        independent = test_predictions.loc[
            ~test_predictions["repeat_of_development_participant"]
        ].copy()
        extra_frames["heldout_excluding_repeat_participants"] = independent
        print(
            f"[SENSITIVITY A] Held-out participants without a development sample: "
            f"n={len(independent)} (PID={int(independent['true_label'].sum())})."
        )

        # (B) Same specification refitted without the earlier samples of the
        # held-out participants, evaluated in all held-out participants.
        keep = ~np.isin(dev_groups, list(shared_groups))
        strict_dev = subset_cohort(dev, keep)
        print(
            f"[SENSITIVITY B] Refitting on development minus {int((~keep).sum())} "
            f"sample(s) from held-out participants: n={len(strict_dev.y)}."
        )
        strict_predictions, strict_tuning, _ = fit_final_and_predict_test(
            strict_dev,
            test,
            OUTPUT_DIR,
            save_models=False,
            label="development minus held-out participants' earlier samples",
        )
        strict_predictions.to_csv(
            OUTPUT_DIR / "heldout_predictions_strict_refit.csv", index=False
        )
        strict_tuning.to_csv(
            OUTPUT_DIR / "final_model_hyperparameters_strict_refit.csv", index=False
        )
        extra_frames["heldout_strict_refit"] = strict_predictions

    metrics = compile_metrics(oof, test_predictions, extra_frames)

    oof.to_csv(OUTPUT_DIR / "development_nested_oof_predictions.csv", index=False)
    test_predictions.to_csv(OUTPUT_DIR / "heldout_predictions.csv", index=False)
    fold_tuning.to_csv(OUTPUT_DIR / "nested_cv_hyperparameters.csv", index=False)
    final_tuning.to_csv(OUTPUT_DIR / "final_model_hyperparameters.csv", index=False)
    metrics.to_csv(OUTPUT_DIR / "performance_metrics_with_95CI.csv", index=False)

    plot_roc_and_pr(oof, test_predictions, OUTPUT_DIR)
    plot_confusion_matrices(oof, test_predictions, OUTPUT_DIR)
    plot_calibration(oof, test_predictions, OUTPUT_DIR)
    if RUN_EXPLORATORY_LASSO:
        print("\nRunning exploratory development-only whole-transcriptome LASSO...")
        full_dev_expression, gene_symbol_map = load_full_development_transcriptome(
            legacy_sample_ids=legacy_dev.sample_ids,
            supplemental_sample_ids=supplemental_dev.sample_ids,
            final_sample_order=dev.sample_ids,
        )
        (
            lasso_oof,
            lasso_fold_genes,
            lasso_stability,
            lasso_tuning,
            lasso_overlap,
            lasso_metrics,
        ) = nested_lasso_feature_selection(
            dev=dev,
            full_expression=full_dev_expression,
            symbol_map=gene_symbol_map,
        )
        lasso_final_genes, lasso_final_summary, lasso_final_model = (
            fit_final_development_lasso(
                dev=dev,
                full_expression=full_dev_expression,
                symbol_map=gene_symbol_map,
                output_dir=OUTPUT_DIR,
            )
        )

        # How much of the locked-feature internal estimate could be optimism
        # from feature selection performed outside the folds? Same participants,
        # same outer folds; only the feature-selection step differs.
        paired_auc_difference(
            y_true=dev.y,
            probability_a=oof["ensemble_probability"].to_numpy(),
            probability_b=lasso_oof["lasso_probability"].to_numpy(),
            label_a="PrimDx locked features (nested CV OOF)",
            label_b="Whole-transcriptome LASSO, selection inside folds (nested CV OOF)",
            seed=RANDOM_STATE + 6000,
        ).to_csv(OUTPUT_DIR / "lasso_vs_locked_oof_auc_difference.csv", index=False)

        if LASSO_EVALUATE_HELDOUT:
            lasso_heldout, lasso_heldout_metrics = evaluate_development_lasso_on_heldout(
                fitted_lasso=lasso_final_model,
                development_gene_ids=full_dev_expression.columns,
                test=test,
            )
            lasso_heldout.to_csv(
                OUTPUT_DIR / "lasso_heldout_predictions.csv", index=False
            )
            lasso_heldout_metrics.to_csv(
                OUTPUT_DIR / "lasso_heldout_metrics_with_95CI.csv", index=False
            )

        lasso_oof.to_csv(
            OUTPUT_DIR / "lasso_development_nested_oof_predictions.csv",
            index=False,
        )
        lasso_fold_genes.to_csv(
            OUTPUT_DIR / "lasso_selected_genes_by_outer_fold.csv",
            index=False,
        )
        lasso_stability.to_csv(
            OUTPUT_DIR / "lasso_feature_selection_stability.csv",
            index=False,
        )
        lasso_tuning.to_csv(
            OUTPUT_DIR / "lasso_nested_cv_hyperparameters.csv",
            index=False,
        )
        lasso_overlap.to_csv(
            OUTPUT_DIR / "lasso_overlap_with_locked_feature_sets.csv",
            index=False,
        )
        lasso_metrics.to_csv(
            OUTPUT_DIR / "lasso_development_oof_metrics_with_95CI.csv",
            index=False,
        )
        lasso_final_genes.to_csv(
            OUTPUT_DIR / "lasso_final_development_selected_genes.csv",
            index=False,
        )
        lasso_final_summary.to_csv(
            OUTPUT_DIR / "lasso_final_development_summary.csv",
            index=False,
        )
        plot_lasso_results(lasso_oof, lasso_stability, OUTPUT_DIR)

        top_stable = lasso_stability.head(20)[
            [
                "gene_id",
                "symbol",
                "selected_folds",
                "selection_frequency",
                "mean_absolute_coefficient",
                "in_any_locked_set",
            ]
        ]
        print("\n[LASSO] Top stable genes across outer folds:")
        print(top_stable.to_string(index=False))
        lasso_metric_view = lasso_metrics.set_index("metric")["estimate"]
        print(
            "\n[LASSO] Development nested OOF: "
            f"accuracy={lasso_metric_view['accuracy']:.3f}, "
            f"F1={lasso_metric_view['f1']:.3f}, "
            f"ROC-AUC={lasso_metric_view['roc_auc']:.3f}, "
            f"sensitivity={lasso_metric_view['sensitivity']:.3f}, "
            f"specificity={lasso_metric_view['specificity']:.3f}."
        )

    save_environment(OUTPUT_DIR)

    print(f"Done. Results saved to: {OUTPUT_DIR}")
    print(
        metrics.query("model == 'ensemble' and subgroup == 'all'")
        .pivot(index=["dataset", "model"], columns="metric", values="estimate")
        [["accuracy", "f1", "roc_auc", "sensitivity", "specificity"]]
        .round(3)
    )


if __name__ == "__main__":
    main()
