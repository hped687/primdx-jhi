# -*- coding: utf-8 -*-
"""
PrimDx reviewer-requested analyses (JHI revision, round 1)
==========================================================

Run this AFTER primdx_locked_revalidation_with_lasso.py. It reads that
script's participant-level predictions and the clinical record workbook
(Blood_Count_and_Drug_Info.xlsx) and writes everything to
OUTPUT_DIR / "reviewer_analyses".

It never refits, retunes or re-thresholds PrimDx. Development participants are
represented by their nested-CV out-of-fold probability and held-out
participants by their locked-model probability.

Analyses and the reviewer comment each one answers
--------------------------------------------------
A. Harmonised clinical annotations (input to everything below; REVIEW THIS
   TABLE - several flags are parsed from free text).
B. Genetic confirmation: which PI cases have a reported molecular diagnosis,
   and does performance differ?                              (Reviewer 1, #4)
C. Clinical status at sampling (CRP, immunoglobulin replacement,
   immunomodulators, antibiotics, recent infections) and whether it is
   associated with the PrimDx probability or with errors.     (Reviewer 2, #1)
D. Interval between the RNA sample and each laboratory panel. (Reviewer 2, #1;
                                                               Reviewer 1, #5)
E. Laboratory-only comparator models without transcriptomics, and the
   incremental value of PrimDx over them.                     (Reviewer 2, #4)
F. Precision and power of the present cohorts at the locked threshold, and
   sample sizes for prospective validation.                   (Reviewer 2, #2)
G. manuscript_fill_in_values.csv: one row per bracketed placeholder ID used in
   the revised manuscript and response letter.

Section F needs no data and can be run alone:
    python primdx_reviewer_analyses.py --power-only
"""

# %% Imports
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from primdx_locked_revalidation_with_lasso import (
    BASE_DIR,
    LOCKED_THRESHOLD,
    N_BOOTSTRAP,
    OUTPUT_DIR,
    RANDOM_STATE,
    _configured_path,
    participant_group,
    participant_key,
    stratified_participant_splits,
)


# %% User configuration
CLINICAL_XLSX = _configured_path(
    "CLINICAL_XLSX", BASE_DIR / "Blood_Count_and_Drug_Info.xlsx"
)
REVIEW_DIR = OUTPUT_DIR / "reviewer_analyses"

# Optional clinician-reviewed override for the genetic classification. If this
# file exists it replaces the automatic free-text classification. Columns:
# sample_id, genetic_category, gene_reported. Start from the genetics columns
# of clinical_annotations_harmonised.csv.
GENETIC_REVIEW_CSV = REVIEW_DIR / "genetic_status_reviewed.csv"

# Workbook column names (pandas appends .1/.2/.3 to repeated headers).
COL_ID = "Sample ID"
COL_DIAGNOSIS = "Diagnosis"
COL_SEX = "Gender"
COL_AGE = "Age at screening (years)"
COL_VISIT_DATE = "Date screened"            # study visit / RNA sample
COL_FBC_DATE = "Sample collection date"     # full blood count
COL_SUBSET_DATE = "Sample collection date.1"  # lymphocyte subsets
COL_BCELL_DATE = "Sample collection date.2"   # B-cell phenotyping
COL_IG_DATE = "Sample collection date.3"      # immunoglobulins
COL_GENETICS = "Identified genetic variant relevant to PID? ie. NFKB, BTK, PI3K"
COL_CRP = "C-reactive protein"
COL_BRONCHIECTASIS = "Bronchiectasis"
COL_IGRT = "Immunoglobulin replacement (product, dose)"
COL_IGRT_LEGACY = "IVIG/SCIG treatment? If so, record treatment and dose."
COL_IMMUNOMOD = "Immunomodulatory therapy (including steroids)"
COL_STEROID_LEGACY = "Steriod Use? If so, record steroid and dose"
COL_PROPHYLAXIS = "Prophylactic antibiotics"
COL_ANTIBIOTIC_LEGACY = "Antibiotics Use? If so, record antibiotic and dose"
COL_INFECTIONS = "No. infections requiring antibiotics in the last year"
COL_HOSPITALISATIONS = "No of hospitalisations in the last year"

# If the visit date is missing, the full-blood-count date is used as the RNA
# sampling date. CONFIRM this assumption for the 200-series and IMM records.
RNA_DATE_FALLBACK_TO_FBC_DATE = True

FBC_COLUMNS = {
    "haemoglobin": "Haemoglobin (g/dL)",
    "white_cells": "White blood cells",
    "neutrophils": "Neutrophils",
    "lymphocytes": "Lymphocytes",
    "monocytes": "Monocytes",
    "eosinophils": "Eosinophils",
    "basophils": "Basophils",
}
# Panels reported as "absolute (percent)".
SUBSET_COLUMNS = {
    "t_cells": "T cells",
    "nk_cells": "NK cells",
    "cd4_t_cells": "CD4 T cells",
    "cd8_t_cells": "CD8 T cells",
    "b_cells": "absolute B cells",
    "naive_b": "naïve B cells",
    "memory_b": "memory B cells",
    "switched_memory_b": "switched mem B cells",
}
IG_COLUMNS = {"igm": "IgM", "igg": "IgG", "iga": "IgA"}

CRP_ELEVATED_MG_L = 10.0
COMPARATOR_REPEATS = 20
COMPARATOR_FOLDS = 5
MIN_GROUP_N_FOR_TEST = 5

# Used by --power-only, or when prediction files are not present: the cohort
# sizes reported in the manuscript.
DEFAULT_COUNTS = {
    "development": {"pi": 63, "non_pi": 83},
    "heldout": {"pi": 9, "non_pi": 18},
}

FILL: dict[str, tuple[str, str]] = {}


def fill(placeholder: str, description: str, value: str) -> None:
    """Register a value for a bracketed placeholder in the manuscript."""
    FILL[placeholder] = (description, value)


# %% Small statistics helpers
def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    low = 0.0 if successes == 0 else stats.beta.ppf(alpha / 2, successes, n - successes + 1)
    high = 1.0 if successes == n else stats.beta.ppf(1 - alpha / 2, successes + 1, n - successes)
    return float(low), float(high)


def proportion_text(successes: int, n: int) -> str:
    if n == 0:
        return "0/0"
    low, high = clopper_pearson(successes, n)
    return f"{successes}/{n} ({100 * successes / n:.1f}%; 95% CI {100 * low:.1f}-{100 * high:.1f}%)"


def median_iqr_text(values: pd.Series, digits: int = 1) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if not len(values):
        return "not available"
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return f"{median:.{digits}f} [{q1:.{digits}f}-{q3:.{digits}f}]; n={len(values)}"


def p_text(p: float) -> str:
    if not np.isfinite(p):
        return "not estimable"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce")
    q = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna().sort_values()
    m = len(valid)
    if not m:
        return q
    adjusted = valid.to_numpy() * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    q.loc[valid.index] = np.clip(adjusted, 0, 1)
    return q


def stratified_bootstrap_auc(
    y: np.ndarray,
    probability: np.ndarray,
    other: np.ndarray | None = None,
    seed: int = RANDOM_STATE,
) -> tuple[float, float, float]:
    """ROC-AUC (or paired AUC difference probability - other) with 95% CI."""
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    rng = np.random.default_rng(seed)
    idx0, idx1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)

    def statistic(index: np.ndarray) -> float:
        value = roc_auc_score(y[index], probability[index])
        if other is not None:
            value -= roc_auc_score(y[index], np.asarray(other, dtype=float)[index])
        return float(value)

    estimate = statistic(np.arange(len(y)))
    draws = np.empty(N_BOOTSTRAP)
    for draw_number in range(N_BOOTSTRAP):
        draw = np.concatenate(
            [rng.choice(idx0, len(idx0), replace=True), rng.choice(idx1, len(idx1), replace=True)]
        )
        draws[draw_number] = statistic(draw)
    low, high = np.quantile(draws, [0.025, 0.975])
    return estimate, float(low), float(high)


def auc_text(estimate: float, low: float, high: float) -> str:
    return f"{estimate:.3f} (95% CI {low:.3f}-{high:.3f})"


# %% A. Clinical record harmonisation
def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return str(value).strip() == "" or str(value).strip().lower() in {"nan", "nat", "none"}


def parse_number(value: Any) -> float:
    """First number in a cell. '<x' becomes x/2, matching the manuscript rule."""
    if _is_blank(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    match = re.match(r"^\s*(<)?\s*(\d+(?:\.\d+)?)", text)
    if not match:
        return np.nan
    number = float(match.group(2))
    return number / 2 if match.group(1) else number


def parse_absolute_percent(value: Any) -> tuple[float, float]:
    """'0.54 (69%)' -> (0.54, 69.0); 'NA (89.4%)' -> (nan, 89.4)."""
    if _is_blank(value):
        return np.nan, np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value), np.nan
    text = str(value).strip()
    absolute = parse_number(text)
    percent_match = re.search(r"\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)", text)
    percent = float(percent_match.group(1)) if percent_match else np.nan
    return absolute, percent


def parse_date(value: Any) -> pd.Timestamp:
    """Accept genuine dates only; stray numbers in date columns become NaT."""
    if isinstance(value, pd.Timestamp):
        return value
    if hasattr(value, "year") and hasattr(value, "month"):
        return pd.Timestamp(value)
    return pd.NaT


def yes_no_flag(value: Any) -> float:
    """1 = recorded yes/any drug named, 0 = recorded no, NaN = not recorded."""
    if _is_blank(value):
        return np.nan
    text = str(value).strip().lower()
    if text in {"n", "no", "n/a", "na", "nil", "none"} or re.match(r"^(n|no)\b", text):
        return 0.0
    return 1.0


IGRT_PATTERN = re.compile(r"ivig|scig|intragam|privigen|hizentra|cuvitru|evogam", re.I)
B_CELL_DEPLETION_PATTERN = re.compile(r"rituximab|obinutuzumab|ocrelizumab", re.I)
SYSTEMIC_STEROID_PATTERN = re.compile(r"prednisolone|prednisone|dexamethasone|hydrocortisone", re.I)
NOT_CURRENT_PATTERN = re.compile(r"previous|ceased|stopped|finished", re.I)

GENE_PATTERNS: list[tuple[str, str]] = [
    (r"nf-?kb1", "NFKB1"), (r"nf-?kb2", "NFKB2"), (r"btk|xla", "BTK"),
    (r"pi3k|pik3cd", "PIK3CD"), (r"cxcr4|whim", "CXCR4"), (r"ctla4", "CTLA4"),
    (r"ikaros|ikzf1", "IKZF1"), (r"taci|tnfrsf13b", "TNFRSF13B"), (r"tcf3", "TCF3"),
    (r"zap70", "ZAP70"), (r"\bung\b", "UNG"), (r"\bmsh", "MSH"), (r"cd19", "CD19"),
    (r"\bfas\b", "FAS"), (r"irf2bp2", "IRF2BP2"),
]
SYNDROMIC_DIAGNOSIS_PATTERN = re.compile(
    r"xla|x-linked agamma|btk|pi3k|whim|cxcr4|ctla4|ikaros|de ?george|digeorge|kabuki", re.I
)


def classify_genetics(variant: Any, diagnosis: Any) -> tuple[str, str]:
    """Draft classification of the free-text genetics field.

    variant_reported           a gene/variant is named as the finding
    variant_uncertain          VUS, 'suspected' or queried
    tested_no_variant          tested, nil identified
    tested_result_unavailable  tested, result not in the record
    not_recorded               no entry
    A named variant is not proof of causality (for example TNFRSF13B/TACI
    variants are usually risk alleles). The treating clinicians must confirm
    this column; see GENETIC_REVIEW_CSV.
    """
    diagnosis_text = "" if _is_blank(diagnosis) else str(diagnosis)
    if _is_blank(variant):
        return "not_recorded", ""
    text = str(variant).strip()
    lowered = text.lower()
    genes = [symbol for pattern, symbol in GENE_PATTERNS if re.search(pattern, lowered)]
    gene_text = ";".join(dict.fromkeys(genes))
    if "nil identified" in lowered:
        return "tested_no_variant", ""
    if "result unavailable" in lowered:
        return "tested_result_unavailable", gene_text
    if "vus" in lowered or "?" in lowered or "suspected" in lowered:
        return "variant_uncertain", gene_text
    if not gene_text and SYNDROMIC_DIAGNOSIS_PATTERN.search(diagnosis_text):
        gene_text = ";".join(
            dict.fromkeys(
                symbol for pattern, symbol in GENE_PATTERNS
                if re.search(pattern, diagnosis_text.lower())
            )
        )
    return "variant_reported", gene_text


def load_clinical(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Clinical workbook not found: {path}")
    raw = pd.read_excel(path, header=0)
    raw = raw.dropna(how="all")
    raw = raw.loc[~raw[COL_ID].map(_is_blank)].copy()

    def column(name: str) -> pd.Series:
        if name in raw.columns:
            return raw[name]
        print(f"[CLINICAL] Column not found and treated as empty: {name!r}")
        return pd.Series([np.nan] * len(raw), index=raw.index, dtype=object)

    out = pd.DataFrame(index=raw.index)
    out["sample_id"] = raw[COL_ID].astype(str).str.strip()
    out["merge_key"] = out["sample_id"].map(participant_key)
    out["participant_group"] = out["sample_id"].map(participant_group)
    out["is_repeat_sample"] = out["merge_key"] != out["participant_group"]
    out["site"] = column("Study").astype(str).str.strip()
    out["diagnosis_text"] = column(COL_DIAGNOSIS)
    out["sex"] = column(COL_SEX)
    out["age_years"] = column(COL_AGE).map(parse_number)

    # Genetics
    genetics = [
        classify_genetics(variant, diagnosis)
        for variant, diagnosis in zip(column(COL_GENETICS), column(COL_DIAGNOSIS))
    ]
    out["genetic_text"] = column(COL_GENETICS)
    out["genetic_category"] = [item[0] for item in genetics]
    out["gene_reported"] = [item[1] for item in genetics]
    out["diagnosis_implies_molecular_cause"] = [
        bool(SYNDROMIC_DIAGNOSIS_PATTERN.search("" if _is_blank(d) else str(d)))
        for d in column(COL_DIAGNOSIS)
    ]

    # Clinical status at sampling
    out["crp_mg_l"] = column(COL_CRP).map(parse_number)
    out["crp_elevated"] = np.where(
        out["crp_mg_l"].isna(), np.nan, (out["crp_mg_l"] > CRP_ELEVATED_MG_L).astype(float)
    )
    out["bronchiectasis_recorded"] = column(COL_BRONCHIECTASIS).map(yes_no_flag)

    igrt_text = column(COL_IGRT).where(~column(COL_IGRT).map(_is_blank), column(COL_IGRT_LEGACY))
    out["igrt_text"] = igrt_text

    def igrt_flag(value: Any) -> float:
        if _is_blank(value):
            return np.nan
        text = str(value)
        if IGRT_PATTERN.search(text):
            return 0.0 if re.match(r"^\s*n\b", text.lower()) else 1.0
        if yes_no_flag(value) == 0.0:
            return 0.0
        return np.nan  # e.g. an antibody therapy entered in the IVIG/SCIG column

    out["igrt_at_sampling"] = igrt_text.map(igrt_flag)

    immunomod_text = (
        column(COL_IMMUNOMOD).astype(object).where(~column(COL_IMMUNOMOD).map(_is_blank), "")
        .astype(str)
        + " | "
        + column(COL_STEROID_LEGACY).astype(object).where(~column(COL_STEROID_LEGACY).map(_is_blank), "").astype(str)
        + " | "
        + column(COL_IGRT_LEGACY).astype(object).where(~column(COL_IGRT_LEGACY).map(_is_blank), "").astype(str)
    )
    out["immunomodulatory_text"] = column(COL_IMMUNOMOD)

    def immunomod_flag(value: Any) -> float:
        if _is_blank(value):
            return np.nan
        flag = yes_no_flag(value)
        if flag == 1.0:
            # "previous X (ceased ...)" with nothing current is recorded as not current.
            parts = [part for part in re.split(r",| and ", str(value)) if part.strip()]
            if parts and all(NOT_CURRENT_PATTERN.search(part) for part in parts):
                return 0.0
        return flag

    out["immunomodulatory_therapy"] = column(COL_IMMUNOMOD).map(immunomod_flag)
    out["b_cell_depleting_therapy_ever"] = immunomod_text.map(
        lambda text: 1.0 if B_CELL_DEPLETION_PATTERN.search(text) else np.nan
    )
    recorded = ~column(COL_IMMUNOMOD).map(_is_blank)
    out.loc[recorded & out["b_cell_depleting_therapy_ever"].isna(), "b_cell_depleting_therapy_ever"] = 0.0
    out["systemic_steroid_recorded"] = immunomod_text.map(
        lambda text: 1.0 if SYSTEMIC_STEROID_PATTERN.search(text) else np.nan
    )
    out.loc[recorded & out["systemic_steroid_recorded"].isna(), "systemic_steroid_recorded"] = 0.0

    antibiotic_text = column(COL_PROPHYLAXIS).where(
        ~column(COL_PROPHYLAXIS).map(_is_blank), column(COL_ANTIBIOTIC_LEGACY)
    )
    out["antibiotic_text"] = antibiotic_text
    out["antibiotic_recorded"] = antibiotic_text.map(yes_no_flag)
    out["infections_last_year"] = column(COL_INFECTIONS).map(parse_number)
    out["hospitalisations_last_year"] = column(COL_HOSPITALISATIONS).map(parse_number)

    # Laboratory values
    for name, source in FBC_COLUMNS.items():
        out[f"fbc_{name}"] = column(source).map(parse_number)
    for name, source in SUBSET_COLUMNS.items():
        parsed = column(source).map(parse_absolute_percent)
        out[f"{name}_abs"] = [item[0] for item in parsed]
        out[f"{name}_pct"] = [item[1] for item in parsed]
    for name, source in IG_COLUMNS.items():
        out[name] = column(source).map(parse_number)

    # Dates and intervals (days from the RNA sample; negative = lab done earlier)
    visit = column(COL_VISIT_DATE).map(parse_date)
    fbc_date = column(COL_FBC_DATE).map(parse_date)
    rna_date = visit.where(visit.notna(), fbc_date) if RNA_DATE_FALLBACK_TO_FBC_DATE else visit
    out["rna_sample_date"] = rna_date
    out["rna_date_source"] = np.where(
        visit.notna(), "visit_date", np.where(rna_date.notna(), "fbc_date_fallback", "missing")
    )
    for label, source in [
        ("fbc", COL_FBC_DATE),
        ("lymphocyte_subsets", COL_SUBSET_DATE),
        ("b_cell_phenotype", COL_BCELL_DATE),
        ("immunoglobulins", COL_IG_DATE),
    ]:
        lab_date = column(source).map(parse_date)
        out[f"days_rna_to_{label}"] = (
            pd.to_datetime(lab_date) - pd.to_datetime(rna_date)
        ).dt.days

    # Optional clinician-reviewed genetics override
    if GENETIC_REVIEW_CSV.exists():
        reviewed = pd.read_csv(GENETIC_REVIEW_CSV)
        reviewed["merge_key"] = reviewed["sample_id"].map(participant_key)
        reviewed = reviewed.drop_duplicates("merge_key").set_index("merge_key")
        keys = out["merge_key"]
        has_review = keys.isin(reviewed.index)
        out.loc[has_review, "genetic_category"] = keys[has_review].map(reviewed["genetic_category"])
        if "gene_reported" in reviewed.columns:
            out.loc[has_review, "gene_reported"] = keys[has_review].map(reviewed["gene_reported"]).fillna("")
        print(f"[CLINICAL] Applied reviewed genetic status for {int(has_review.sum())} records.")
    else:
        print(
            "[CLINICAL] Genetic status is the automatic draft classification. "
            f"Have the clinical team review it and save {GENETIC_REVIEW_CSV.name}."
        )

    duplicated = out["merge_key"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            "Clinical workbook has repeated sample IDs: "
            f"{out.loc[duplicated, 'sample_id'].tolist()}"
        )
    return out.reset_index(drop=True)


def load_predictions() -> pd.DataFrame:
    frames = []
    for cohort, filename in [
        ("development", "development_nested_oof_predictions.csv"),
        ("heldout", "heldout_predictions.csv"),
    ]:
        frame = pd.read_csv(OUTPUT_DIR / filename)
        frame["cohort"] = cohort
        frames.append(frame)
    predictions = pd.concat(frames, ignore_index=True, sort=False)
    predictions["merge_key"] = predictions["sample_id"].map(participant_key)
    predictions["probability"] = predictions["ensemble_probability"].astype(float)
    predictions["primdx_positive"] = (predictions["probability"] >= LOCKED_THRESHOLD).astype(int)
    predictions["correct"] = (predictions["primdx_positive"] == predictions["true_label"]).astype(int)
    keep = [
        "sample_id", "merge_key", "cohort", "true_label", "clinical_group",
        "probability", "primdx_positive", "correct",
    ]
    return predictions[keep]


def merge_clinical(predictions: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    merged = predictions.merge(
        clinical.drop(columns=["sample_id"]), on="merge_key", how="left", indicator=True
    )
    merged["has_clinical_record"] = merged["_merge"] == "both"
    merged = merged.drop(columns="_merge")
    merged["participant_group"] = merged["sample_id"].map(participant_group)
    merged["is_repeat_sample"] = merged["merge_key"] != merged["participant_group"]

    unmatched_clinical = clinical.loc[~clinical["merge_key"].isin(predictions["merge_key"])]
    report = pd.concat(
        [
            merged.loc[~merged["has_clinical_record"], ["sample_id", "cohort", "clinical_group"]]
            .assign(issue="analysed sample without a clinical record"),
            unmatched_clinical[["sample_id", "diagnosis_text"]]
            .rename(columns={"diagnosis_text": "clinical_group"})
            .assign(cohort="", issue="clinical record without an analysed sample"),
        ],
        ignore_index=True,
    )
    report.to_csv(REVIEW_DIR / "clinical_merge_report.csv", index=False)
    by_group = merged.groupby("clinical_group")["has_clinical_record"].agg(["sum", "count"])
    print("[CLINICAL] Analysed samples with a clinical record, by group:")
    print(by_group.rename(columns={"sum": "with_record", "count": "analysed"}).to_string())
    non_healthy_missing = merged.loc[
        ~merged["has_clinical_record"] & (merged["clinical_group"] != "Healthy")
    ]
    if len(non_healthy_missing):
        print(
            f"[CLINICAL] {len(non_healthy_missing)} PI/NCFB samples have no clinical "
            "record. If this is unexpected, the sample IDs are probably written "
            "differently in the workbook and the expression file; see "
            "clinical_merge_report.csv."
        )
    return merged


# %% B. Genetic confirmation (Reviewer 1, comment 4)
def genetic_analysis(merged: pd.DataFrame) -> None:
    pi = merged.loc[(merged["true_label"] == 1)].copy()
    pi["genetic_category"] = pi["genetic_category"].fillna("no_clinical_record")
    pi["molecular_diagnosis_reported"] = pi["genetic_category"].eq("variant_reported")

    listing = pi[
        [
            "sample_id", "participant_group", "is_repeat_sample", "cohort", "diagnosis_text",
            "genetic_category", "gene_reported", "genetic_text",
            "diagnosis_implies_molecular_cause", "probability", "primdx_positive",
        ]
    ].sort_values(["genetic_category", "sample_id"])
    listing.to_csv(REVIEW_DIR / "genetics_participant_listing.csv", index=False)

    rows = []
    for label, frame in [
        *[(category, group) for category, group in pi.groupby("genetic_category")],
        ("ALL: molecular diagnosis reported", pi.loc[pi["molecular_diagnosis_reported"]]),
        ("ALL: no molecular diagnosis reported", pi.loc[~pi["molecular_diagnosis_reported"]]),
        ("ALL PI", pi),
    ]:
        n = len(frame)
        detected = int(frame["primdx_positive"].sum())
        low, high = clopper_pearson(detected, n)
        rows.append(
            {
                "genetic_group": label,
                "n_samples": n,
                "n_participants": frame["participant_group"].nunique(),
                "primdx_positive": detected,
                "sensitivity": detected / n if n else np.nan,
                "ci_2.5": low,
                "ci_97.5": high,
                "median_probability": frame["probability"].median() if n else np.nan,
                "q1_probability": frame["probability"].quantile(0.25) if n else np.nan,
                "q3_probability": frame["probability"].quantile(0.75) if n else np.nan,
            }
        )
    summary = pd.DataFrame(rows)

    yes = pi.loc[pi["molecular_diagnosis_reported"]]
    no = pi.loc[~pi["molecular_diagnosis_reported"]]
    table = [
        [int(yes["primdx_positive"].sum()), int((1 - yes["primdx_positive"]).sum())],
        [int(no["primdx_positive"].sum()), int((1 - no["primdx_positive"]).sum())],
    ]
    fisher_p = stats.fisher_exact(table)[1] if len(yes) and len(no) else np.nan
    mwu_p = (
        stats.mannwhitneyu(yes["probability"], no["probability"], alternative="two-sided").pvalue
        if len(yes) and len(no) else np.nan
    )
    summary["fisher_p_reported_vs_not"] = fisher_p
    summary["mann_whitney_p_probability"] = mwu_p
    summary.to_csv(REVIEW_DIR / "genetics_performance_summary.csv", index=False)

    # Same comparison with one sample per participant (first sample kept).
    first = pi.sort_values("is_repeat_sample").drop_duplicates("participant_group")
    yes1, no1 = first.loc[first["molecular_diagnosis_reported"]], first.loc[~first["molecular_diagnosis_reported"]]

    fill("G1", "PI samples with a molecular diagnosis reported, n", str(len(yes)))
    fill("G2", "PI samples tested with no variant identified, n",
         str(int((pi["genetic_category"] == "tested_no_variant").sum())))
    fill("G3", "PI samples with an uncertain variant, an unavailable result or no genetic entry, n",
         str(int(pi["genetic_category"].isin(
             ["variant_uncertain", "tested_result_unavailable", "not_recorded", "no_clinical_record"]
         ).sum())))
    fill("G4", "Sensitivity at 0.60, molecular diagnosis reported",
         proportion_text(int(yes["primdx_positive"].sum()), len(yes)))
    fill("G5", "Sensitivity at 0.60, no molecular diagnosis reported",
         proportion_text(int(no["primdx_positive"].sum()), len(no)))
    fill("G6", "Fisher exact P, sensitivity reported vs not", p_text(fisher_p))
    fill("G7", "Median [IQR] PrimDx probability, molecular diagnosis reported",
         median_iqr_text(yes["probability"], 2))
    fill("G8", "Median [IQR] PrimDx probability, no molecular diagnosis reported",
         median_iqr_text(no["probability"], 2))
    fill("G9", "Mann-Whitney P, probability reported vs not", p_text(mwu_p))
    fill("G10", "One sample per participant: sensitivity reported / not reported",
         f"{proportion_text(int(yes1['primdx_positive'].sum()), len(yes1))} vs "
         f"{proportion_text(int(no1['primdx_positive'].sum()), len(no1))}")
    genes = (
        yes["gene_reported"].replace("", np.nan).dropna().str.split(";").explode().value_counts()
    )
    fill("G11", "Genes named among reported molecular diagnoses (n samples)",
         ", ".join(f"{gene} ({count})" for gene, count in genes.items()) or "none recorded")
    print("[B] Genetic confirmation analysis written.")


# %% C. Clinical status at sampling (Reviewer 2, comment 1)
STATUS_BINARY = {
    "igrt_at_sampling": "Immunoglobulin replacement at sampling",
    "immunomodulatory_therapy": "Immunomodulatory therapy (incl. steroids)",
    "systemic_steroid_recorded": "Systemic corticosteroid recorded",
    "b_cell_depleting_therapy_ever": "B-cell-depleting therapy recorded (any time)",
    "antibiotic_recorded": "Antimicrobial prophylaxis or treatment recorded",
    "crp_elevated": f"CRP > {CRP_ELEVATED_MG_L:g} mg/L",
}
STATUS_CONTINUOUS = {
    "crp_mg_l": "CRP (mg/L)",
    "infections_last_year": "Infections requiring antibiotics, previous year",
    "hospitalisations_last_year": "Hospitalisations, previous year",
    "fbc_neutrophils": "Neutrophils (10^9/L)",
    "fbc_white_cells": "White cells (10^9/L)",
}


def clinical_status_analysis(merged: pd.DataFrame) -> None:
    data = merged.loc[merged["has_clinical_record"]].copy()
    groups = {
        "PI": data.loc[data["true_label"] == 1],
        "Non-PI NCFB": data.loc[(data["true_label"] == 0)],
    }

    # Descriptive table
    rows = []
    for column, label in STATUS_BINARY.items():
        row = {"variable": label, "type": "binary"}
        for group_name, frame in groups.items():
            known = frame[column].dropna()
            row[group_name] = (
                f"{int(known.sum())}/{len(known)} ({100 * known.mean():.1f}%)" if len(known) else "not recorded"
            )
            row[f"{group_name} not recorded"] = int(frame[column].isna().sum())
        rows.append(row)
    for column, label in STATUS_CONTINUOUS.items():
        row = {"variable": label, "type": "continuous"}
        for group_name, frame in groups.items():
            row[group_name] = median_iqr_text(frame[column])
            row[f"{group_name} not recorded"] = int(frame[column].isna().sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(REVIEW_DIR / "clinical_status_descriptive.csv", index=False)

    # Association with the PrimDx probability, within diagnostic group so that
    # the PI/non-PI difference itself cannot create the association.
    tests = []
    for group_name, frame in groups.items():
        for column, label in STATUS_CONTINUOUS.items():
            pair = frame[[column, "probability"]].dropna()
            if len(pair) >= MIN_GROUP_N_FOR_TEST and pair[column].nunique() > 1:
                rho, p = stats.spearmanr(pair[column], pair["probability"])
            else:
                rho, p = np.nan, np.nan
            tests.append({"group": group_name, "variable": label, "column": column, "test": "Spearman",
                          "n": len(pair), "statistic": rho, "p": p, "detail": ""})
        for column, label in STATUS_BINARY.items():
            yes = frame.loc[frame[column] == 1, "probability"]
            no = frame.loc[frame[column] == 0, "probability"]
            if len(yes) >= MIN_GROUP_N_FOR_TEST and len(no) >= MIN_GROUP_N_FOR_TEST:
                p = stats.mannwhitneyu(yes, no, alternative="two-sided").pvalue
            else:
                p = np.nan
            tests.append({"group": group_name, "variable": label, "column": column, "test": "Mann-Whitney",
                          "n": len(yes) + len(no),
                          "statistic": (yes.median() - no.median()) if len(yes) and len(no) else np.nan,
                          "p": p,
                          "detail": f"yes n={len(yes)}, median {yes.median():.2f}; no n={len(no)}, median {no.median():.2f}"
                          if len(yes) and len(no) else f"yes n={len(yes)}; no n={len(no)}"})
    tests = pd.DataFrame(tests)
    tests["fdr_q"] = benjamini_hochberg(tests["p"])
    tests.to_csv(REVIEW_DIR / "clinical_status_association_with_probability.csv", index=False)

    # Classification accuracy within strata
    strata_rows = []
    for column, label in STATUS_BINARY.items():
        for level, level_label in [(1.0, "yes"), (0.0, "no")]:
            for group_name, frame in groups.items():
                subset = frame.loc[frame[column] == level]
                correct = int(subset["correct"].sum())
                low, high = clopper_pearson(correct, len(subset))
                strata_rows.append(
                    {"variable": label, "level": level_label, "group": group_name, "n": len(subset),
                     "correctly_classified": correct,
                     "proportion": correct / len(subset) if len(subset) else np.nan,
                     "ci_2.5": low, "ci_97.5": high,
                     "metric": "sensitivity" if group_name == "PI" else "specificity"}
                )
    pd.DataFrame(strata_rows).to_csv(REVIEW_DIR / "clinical_status_stratified_accuracy.csv", index=False)

    # Misclassified participants with their clinical status
    status_columns = [
        "sample_id", "cohort", "clinical_group", "diagnosis_text", "probability", "primdx_positive",
        "crp_mg_l", "igrt_text", "immunomodulatory_text", "antibiotic_text",
        "infections_last_year", "hospitalisations_last_year", "genetic_category", "gene_reported",
    ]
    merged.loc[merged["correct"] == 0, [c for c in status_columns if c in merged.columns]].to_csv(
        REVIEW_DIR / "misclassified_participants_clinical_status.csv", index=False
    )

    pi, ncfb = groups["PI"], groups["Non-PI NCFB"]

    def binary_text(frame: pd.DataFrame, column: str) -> str:
        known = frame[column].dropna()
        return f"{int(known.sum())}/{len(known)}" if len(known) else "not recorded"

    def test_text(group: str, column: str) -> str:
        row = tests.loc[(tests["group"] == group) & (tests["column"] == column)]
        if not len(row) or not np.isfinite(row["p"].iloc[0]):
            return "not estimable (too few participants)"
        row = row.iloc[0]
        if row["test"] == "Spearman":
            return f"rho={row['statistic']:.2f}, P={p_text(row['p'])}, n={int(row['n'])}"
        return f"{row['detail']}; P={p_text(row['p'])}"

    fill("S1", "Analysed PI / non-PI NCFB samples with a clinical-status record",
         f"{len(pi)} / {len(ncfb)}")
    fill("S2", "PI on immunoglobulin replacement at sampling, n/N recorded", binary_text(pi, "igrt_at_sampling"))
    fill("S3", "Immunomodulatory therapy, PI n/N", binary_text(pi, "immunomodulatory_therapy"))
    fill("S4", "Immunomodulatory therapy, non-PI NCFB n/N", binary_text(ncfb, "immunomodulatory_therapy"))
    fill("S5", "Antibiotic recorded, PI n/N", binary_text(pi, "antibiotic_recorded"))
    fill("S6", "Antibiotic recorded, non-PI NCFB n/N", binary_text(ncfb, "antibiotic_recorded"))
    fill("S7", "CRP median [IQR] mg/L, PI", median_iqr_text(pi["crp_mg_l"]))
    fill("S8", "CRP median [IQR] mg/L, non-PI NCFB", median_iqr_text(ncfb["crp_mg_l"]))
    fill("S9", f"CRP > {CRP_ELEVATED_MG_L:g} mg/L, PI / non-PI NCFB n/N",
         f"{binary_text(pi, 'crp_elevated')} / {binary_text(ncfb, 'crp_elevated')}")
    fill("S10", "Probability vs CRP within non-PI NCFB", test_text("Non-PI NCFB", "crp_mg_l"))
    fill("S11", "Probability vs CRP within PI", test_text("PI", "crp_mg_l"))
    fill("S12", "Probability vs infections in previous year within PI", test_text("PI", "infections_last_year"))
    fill("S13", "Probability by immunomodulatory therapy within PI", test_text("PI", "immunomodulatory_therapy"))
    fill("S14", "Probability by immunomodulatory therapy within non-PI NCFB",
         test_text("Non-PI NCFB", "immunomodulatory_therapy"))
    fill("S15", "Probability by antibiotic use within PI", test_text("PI", "antibiotic_recorded"))
    fill("S16", "B-cell-depleting therapy recorded, PI n/N", binary_text(pi, "b_cell_depleting_therapy_ever"))
    fill("S17", "Smallest FDR q across within-group clinical-status tests",
         p_text(float(tests["fdr_q"].min())) if tests["fdr_q"].notna().any() else "not estimable")
    fill("S18", "Analysed non-healthy samples without a clinical-status record, n",
         str(int((~merged["has_clinical_record"] & (merged["clinical_group"] != "Healthy")).sum())))
    print("[C] Clinical status analysis written.")


# %% D. Timing of laboratory panels relative to the RNA sample
def timing_analysis(merged: pd.DataFrame) -> None:
    data = merged.loc[merged["has_clinical_record"]]
    rows = []
    for label in ["fbc", "lymphocyte_subsets", "b_cell_phenotype", "immunoglobulins"]:
        days = pd.to_numeric(data[f"days_rna_to_{label}"], errors="coerce").dropna()
        absolute = days.abs()
        rows.append(
            {
                "panel": label,
                "n_with_both_dates": len(days),
                "median_abs_days": absolute.median() if len(days) else np.nan,
                "q1_abs_days": absolute.quantile(0.25) if len(days) else np.nan,
                "q3_abs_days": absolute.quantile(0.75) if len(days) else np.nan,
                "max_abs_days": absolute.max() if len(days) else np.nan,
                "n_within_30_days": int((absolute <= 30).sum()),
                "n_within_365_days": int((absolute <= 365).sum()),
                "n_lab_before_rna": int((days < 0).sum()),
            }
        )
    timing = pd.DataFrame(rows)
    timing.to_csv(REVIEW_DIR / "lab_timing_relative_to_rna_sample.csv", index=False)
    source = data["rna_date_source"].value_counts().to_dict()

    def interval_text(panel: str) -> str:
        row = timing.loc[timing["panel"] == panel].iloc[0]
        if not row["n_with_both_dates"]:
            return "dates not available"
        return (
            f"median {row['median_abs_days']:.0f} days [IQR {row['q1_abs_days']:.0f}-{row['q3_abs_days']:.0f}], "
            f"{int(row['n_within_365_days'])}/{int(row['n_with_both_dates'])} within 12 months"
        )

    fill("T1", "Interval RNA sample to lymphocyte subsets", interval_text("lymphocyte_subsets"))
    fill("T2", "Interval RNA sample to B-cell phenotyping", interval_text("b_cell_phenotype"))
    fill("T3", "Interval RNA sample to immunoglobulins", interval_text("immunoglobulins"))
    fill("T4", "Interval RNA sample to full blood count", interval_text("fbc"))
    fill("T5", "Source of RNA sampling date (records)", "; ".join(f"{k}: {v}" for k, v in source.items()))
    print("[D] Laboratory timing analysis written.")


# %% E. Laboratory-only comparator models (Reviewer 2, comment 4)
def repeated_cv_probability(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Mean out-of-fold probability over repeated participant-grouped CV."""
    total = np.zeros(len(y))
    for repeat in range(COMPARATOR_REPEATS):
        probability = np.full(len(y), np.nan)
        for train, valid in stratified_participant_splits(y, groups, COMPARATOR_FOLDS, seed + repeat):
            model = Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("lr", LogisticRegression(C=1.0, max_iter=5000)),
                ]
            )
            model.fit(X.iloc[train], y[train])
            probability[valid] = model.predict_proba(X.iloc[valid])[:, 1]
        total += probability
    return total / COMPARATOR_REPEATS


def sensitivity_at_matched_specificity(y: np.ndarray, score: np.ndarray, target_specificity: float) -> float:
    negatives = np.sort(score[y == 0])
    if not len(negatives):
        return np.nan
    for threshold in np.unique(np.concatenate([score, [np.inf]])):
        specificity = float(np.mean(negatives < threshold))
        if specificity >= target_specificity:
            return float(np.mean(score[y == 1] >= threshold))
    return 0.0


def comparator_analysis(merged: pd.DataFrame) -> None:
    # Availability of each conventional panel among analysed participants.
    panels = {
        "Full blood count": [f"fbc_{name}" for name in FBC_COLUMNS if name != "basophils"],
        "CRP": ["crp_mg_l"],
        "Lymphocyte subsets (T, NK, CD4, CD8)": ["t_cells_abs", "nk_cells_abs", "cd4_t_cells_abs", "cd8_t_cells_abs"],
        "B-cell phenotype (naive, memory)": ["naive_b_pct", "memory_b_pct"],
        "Serum IgG, IgA, IgM": ["igg", "iga", "igm"],
    }
    availability = []
    for panel, columns in panels.items():
        complete = merged[columns].notna().all(axis=1)
        availability.append(
            {
                "panel": panel,
                "PI_available": int((complete & (merged["true_label"] == 1)).sum()),
                "PI_analysed": int((merged["true_label"] == 1).sum()),
                "nonPI_NCFB_available": int((complete & (merged["clinical_group"] == "Bronch")).sum()),
                "nonPI_NCFB_analysed": int((merged["clinical_group"] == "Bronch").sum()),
                "healthy_available": int((complete & (merged["clinical_group"] == "Healthy")).sum()),
                "healthy_analysed": int((merged["clinical_group"] == "Healthy").sum()),
            }
        )
    availability = pd.DataFrame(availability)
    availability["comparator_estimable"] = (
        (availability["PI_available"] >= 10) & (availability["nonPI_NCFB_available"] >= 10)
    )
    availability.to_csv(REVIEW_DIR / "comparator_panel_availability.csv", index=False)

    fbc_columns = [f"fbc_{name}" for name in FBC_COLUMNS]
    cohort = merged.loc[
        merged[panels["Full blood count"]].notna().all(axis=1)
        & ((merged["true_label"] == 1) | (merged["clinical_group"] == "Bronch"))
    ].reset_index(drop=True)
    y = cohort["true_label"].to_numpy(dtype=int)
    if min(int(y.sum()), int((1 - y).sum())) < 10:
        print("[E] Too few participants with a full blood count in each class; comparator skipped.")
        fill("M1", "Comparator cohort", "not estimable: fewer than 10 participants per class with a full blood count")
        return

    groups = cohort["participant_group"].to_numpy(dtype=object)
    primdx = cohort["probability"].to_numpy(dtype=float)
    cohort["sex_male"] = np.where(
        cohort["sex"].isna(), np.nan, cohort["sex"].astype(str).str.upper().str.startswith("M").astype(float)
    )
    cohort["primdx_logit"] = np.log(np.clip(primdx, 1e-6, 1 - 1e-6) / (1 - np.clip(primdx, 1e-6, 1 - 1e-6)))

    feature_sets: dict[str, list[str]] = {
        "Full blood count": fbc_columns,
        "Full blood count + CRP": fbc_columns + ["crp_mg_l"],
        "Full blood count + CRP + age + sex": fbc_columns + ["crp_mg_l", "age_years", "sex_male"],
        "Full blood count + PrimDx": fbc_columns + ["primdx_logit"],
        "Full blood count + CRP + PrimDx": fbc_columns + ["crp_mg_l", "primdx_logit"],
    }
    probabilities: dict[str, np.ndarray] = {"PrimDx (locked; no refitting)": primdx}
    for offset, (name, columns) in enumerate(feature_sets.items()):
        usable = [column for column in columns if cohort[column].notna().any()]
        probabilities[name] = repeated_cv_probability(cohort[usable], y, groups, RANDOM_STATE + 100 * offset)

    primdx_specificity = float(np.mean(primdx[y == 0] < LOCKED_THRESHOLD))
    rows = []
    for offset, (name, probability) in enumerate(probabilities.items()):
        auc = stratified_bootstrap_auc(y, probability, seed=RANDOM_STATE + offset)
        row = {
            "model": name,
            "n": len(y), "pi_n": int(y.sum()), "non_pi_ncfb_n": int((1 - y).sum()),
            "roc_auc": auc[0], "auc_ci_2.5": auc[1], "auc_ci_97.5": auc[2],
            "sensitivity_at_primdx_specificity": (
                float(np.mean(primdx[y == 1] >= LOCKED_THRESHOLD)) if name.startswith("PrimDx (")
                else sensitivity_at_matched_specificity(y, probability, primdx_specificity)
            ),
            "matched_specificity": primdx_specificity,
        }
        for reference in ["Full blood count", "Full blood count + CRP"]:
            if name != reference:
                difference = stratified_bootstrap_auc(
                    y, probability, other=probabilities[reference], seed=RANDOM_STATE + 50 + offset
                )
                tag = "fbc" if reference == "Full blood count" else "fbc_crp"
                row[f"auc_minus_{tag}"] = difference[0]
                row[f"auc_minus_{tag}_ci_2.5"] = difference[1]
                row[f"auc_minus_{tag}_ci_97.5"] = difference[2]
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(REVIEW_DIR / "comparator_models_performance.csv", index=False)
    out = cohort[["sample_id", "cohort", "clinical_group", "true_label"]].copy()
    for name, probability in probabilities.items():
        out[name] = probability
    out.to_csv(REVIEW_DIR / "comparator_models_predictions.csv", index=False)

    def row_of(name: str) -> pd.Series:
        return results.loc[results["model"] == name].iloc[0]

    def auc_of(name: str) -> str:
        row = row_of(name)
        return auc_text(row["roc_auc"], row["auc_ci_2.5"], row["auc_ci_97.5"])

    def difference_of(name: str, tag: str) -> str:
        row = row_of(name)
        return (
            f"{row[f'auc_minus_{tag}']:+.3f} "
            f"(95% CI {row[f'auc_minus_{tag}_ci_2.5']:+.3f} to {row[f'auc_minus_{tag}_ci_97.5']:+.3f})"
        )

    fill("M1", "Comparator cohort with a full blood count, PI / non-PI NCFB",
         f"{int(y.sum())} / {int((1 - y).sum())}")
    fill("M2", "ROC-AUC, full blood count model", auc_of("Full blood count"))
    fill("M3", "ROC-AUC, full blood count + CRP model", auc_of("Full blood count + CRP"))
    fill("M4", "ROC-AUC, PrimDx in the same participants", auc_of("PrimDx (locked; no refitting)"))
    fill("M5", "AUC difference, PrimDx minus full blood count model",
         difference_of("PrimDx (locked; no refitting)", "fbc"))
    fill("M6", "AUC difference, PrimDx minus full blood count + CRP model",
         difference_of("PrimDx (locked; no refitting)", "fbc_crp"))
    fill("M7", "ROC-AUC, full blood count + PrimDx", auc_of("Full blood count + PrimDx"))
    fill("M8", "AUC gain from adding PrimDx to the full blood count model",
         difference_of("Full blood count + PrimDx", "fbc"))
    fill("M9", "Sensitivity at PrimDx-matched specificity: PrimDx vs full blood count + CRP",
         f"{100 * row_of('PrimDx (locked; no refitting)')['sensitivity_at_primdx_specificity']:.1f}% vs "
         f"{100 * row_of('Full blood count + CRP')['sensitivity_at_primdx_specificity']:.1f}% "
         f"(specificity {100 * primdx_specificity:.1f}%)")
    fill("M10", "ROC-AUC, full blood count + CRP + age + sex", auc_of("Full blood count + CRP + age + sex"))
    not_estimable = availability.loc[~availability["comparator_estimable"], "panel"].tolist()
    fill("M11", "Conventional panels with too few non-PI measurements for a comparator",
         "; ".join(not_estimable) or "none")
    print("[E] Comparator model analysis written.")


# %% F. Precision, power and prospective sample size (Reviewer 2, comment 2)
def exact_binomial_power(n: int, p_null: float, p_true: float, alpha: float = 0.05) -> tuple[int, float, float]:
    """One-sided exact test of H0: p <= p_null. Returns (critical k, attained alpha, power)."""
    k = int(stats.binom.isf(alpha, n, p_null)) + 1
    while k > 0 and float(stats.binom.sf(k - 2, n, p_null)) <= alpha:
        k -= 1
    while k <= n and float(stats.binom.sf(k - 1, n, p_null)) > alpha:
        k += 1
    if k > n:
        return n + 1, 0.0, 0.0
    return k, float(stats.binom.sf(k - 1, n, p_null)), float(stats.binom.sf(k - 1, n, p_true))


def hanley_mcneil_se(auc: float, n_pos: int, n_neg: int) -> float:
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    variance = (
        auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2) + (n_neg - 1) * (q2 - auc ** 2)
    ) / (n_pos * n_neg)
    return math.sqrt(max(variance, 0.0))


def auc_power(auc_null: float, auc_true: float, n_pos: int, n_neg: int, alpha: float = 0.05) -> float:
    """One-sided normal-approximation power for H0: AUC <= auc_null."""
    se_null = hanley_mcneil_se(auc_null, n_pos, n_neg)
    se_true = hanley_mcneil_se(auc_true, n_pos, n_neg)
    z = (auc_true - auc_null - stats.norm.ppf(1 - alpha) * se_null) / se_true
    return float(stats.norm.cdf(z))


def fisher_power(n_pi: int, n_non: int, sensitivity: float, specificity: float, alpha: float = 0.05) -> float:
    """Power of a two-sided Fisher exact test to show that the proportion of
    PrimDx-positive results differs between PI and non-PI at the locked threshold."""
    power = 0.0
    pmf_pi = stats.binom.pmf(np.arange(n_pi + 1), n_pi, sensitivity)
    pmf_non = stats.binom.pmf(np.arange(n_non + 1), n_non, 1 - specificity)
    for positive_pi in range(n_pi + 1):
        if pmf_pi[positive_pi] < 1e-12:
            continue
        for positive_non in range(n_non + 1):
            weight = pmf_pi[positive_pi] * pmf_non[positive_non]
            if weight < 1e-12:
                continue
            table = [[positive_pi, n_pi - positive_pi], [positive_non, n_non - positive_non]]
            if stats.fisher_exact(table)[1] < alpha:
                power += weight
    return float(power)


def n_for_lower_bound(p_true: float, p_floor: float, power: float, alpha_two_sided: float = 0.05) -> int:
    """Smallest n for which the exact two-sided 95% lower confidence limit
    exceeds p_floor with the stated probability, for this n AND every larger n
    up to the search limit (exact binomial power is not monotone in n)."""
    limit = 1500
    achieved = np.zeros(limit + 1, dtype=bool)
    for n in range(5, limit + 1):
        _, _, value = exact_binomial_power(n, p_floor, p_true, alpha_two_sided / 2)
        achieved[n] = value >= power
    failing = np.flatnonzero(~achieved[5:]) + 5
    if not len(failing):
        return 5
    answer = int(failing.max()) + 1
    return answer if answer <= limit else -1


def n_for_half_width(p: float, half_width: float) -> int:
    """Smallest n giving a Wilson 95% interval no wider than +/- half_width."""
    z = stats.norm.ppf(0.975)
    for n in range(5, 100000):
        width = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
        if width <= half_width:
            return n
    return -1


def power_analysis(counts: dict[str, dict[str, int]]) -> None:
    held, dev = counts["heldout"], counts["development"]

    # 1. Precision actually achieved: exact interval width at the observed counts.
    precision_rows = []
    for cohort_name, cohort_counts in counts.items():
        for label, n in [("sensitivity (PI)", cohort_counts["pi"]), ("specificity (non-PI)", cohort_counts["non_pi"])]:
            for proportion in [0.75, 0.85, 0.90, 0.95]:
                successes = int(round(proportion * n))
                low, high = clopper_pearson(successes, n)
                precision_rows.append(
                    {"cohort": cohort_name, "measure": label, "n": n,
                     "illustrative_successes": successes, "proportion": successes / n,
                     "exact_ci_2.5": low, "exact_ci_97.5": high, "ci_width": high - low}
                )
    pd.DataFrame(precision_rows).to_csv(REVIEW_DIR / "power_precision_exact_ci.csv", index=False)

    # 2. Power of each cohort for one-sided exact tests against a minimum acceptable value.
    binomial_rows = []
    for cohort_name, cohort_counts in counts.items():
        for label, n in [("sensitivity", cohort_counts["pi"]), ("specificity", cohort_counts["non_pi"])]:
            for p_null in [0.50, 0.60, 0.70, 0.80]:
                for p_true in [0.75, 0.80, 0.85, 0.90, 0.95]:
                    if p_true <= p_null:
                        continue
                    critical, attained, power = exact_binomial_power(n, p_null, p_true)
                    binomial_rows.append(
                        {"cohort": cohort_name, "measure": label, "n": n, "null_value": p_null,
                         "true_value": p_true, "critical_count": critical,
                         "attained_alpha": attained, "power": power}
                    )
    binomial = pd.DataFrame(binomial_rows)
    binomial.to_csv(REVIEW_DIR / "power_exact_binomial.csv", index=False)

    # 3. Power for discrimination (ROC-AUC).
    auc_rows = []
    for cohort_name, cohort_counts in counts.items():
        for auc_null in [0.50, 0.70, 0.80]:
            for auc_true in [0.80, 0.85, 0.90, 0.95]:
                if auc_true <= auc_null:
                    continue
                auc_rows.append(
                    {"cohort": cohort_name, "pi_n": cohort_counts["pi"], "non_pi_n": cohort_counts["non_pi"],
                     "null_auc": auc_null, "true_auc": auc_true,
                     "se_at_true_auc": hanley_mcneil_se(auc_true, cohort_counts["pi"], cohort_counts["non_pi"]),
                     "power": auc_power(auc_null, auc_true, cohort_counts["pi"], cohort_counts["non_pi"])}
                )
    auc_table = pd.DataFrame(auc_rows)
    auc_table.to_csv(REVIEW_DIR / "power_roc_auc.csv", index=False)

    # 4. Power to detect a PI vs non-PI difference in positive calls at the locked threshold.
    fisher_rows = []
    for cohort_name, cohort_counts in counts.items():
        for sensitivity, specificity in [(0.60, 0.80), (0.70, 0.85), (0.75, 0.90), (0.85, 0.90), (0.90, 0.90)]:
            fisher_rows.append(
                {"cohort": cohort_name, "pi_n": cohort_counts["pi"], "non_pi_n": cohort_counts["non_pi"],
                 "true_sensitivity": sensitivity, "true_specificity": specificity,
                 "power": fisher_power(cohort_counts["pi"], cohort_counts["non_pi"], sensitivity, specificity)}
            )
    fisher = pd.DataFrame(fisher_rows)
    fisher.to_csv(REVIEW_DIR / "power_fisher_positive_call_difference.csv", index=False)

    # 5. Sample size for prospective validation.
    size_rows = []
    for measure, p_true, p_floor in [
        ("sensitivity", 0.85, 0.70), ("sensitivity", 0.90, 0.75), ("sensitivity", 0.85, 0.75),
        ("specificity", 0.90, 0.80), ("specificity", 0.95, 0.85), ("specificity", 0.90, 0.85),
    ]:
        for power in [0.80, 0.90]:
            size_rows.append(
                {"measure": measure, "expected_value": p_true, "minimum_acceptable_value": p_floor,
                 "power": power, "n_required_in_class": n_for_lower_bound(p_true, p_floor, power)}
            )
    sizes = pd.DataFrame(size_rows)
    sizes.to_csv(REVIEW_DIR / "sample_size_prospective_lower_bound.csv", index=False)

    width_rows = []
    for p in [0.85, 0.90]:
        for half_width in [0.10, 0.075, 0.05]:
            width_rows.append({"expected_value": p, "ci_half_width": half_width,
                               "n_required_in_class": n_for_half_width(p, half_width)})
    widths = pd.DataFrame(width_rows)
    widths.to_csv(REVIEW_DIR / "sample_size_prospective_precision.csv", index=False)

    def size(measure: str, p_true: float, p_floor: float, power: float) -> int:
        row = sizes.loc[
            (sizes["measure"] == measure) & np.isclose(sizes["expected_value"], p_true)
            & np.isclose(sizes["minimum_acceptable_value"], p_floor) & np.isclose(sizes["power"], power)
        ]
        return int(row["n_required_in_class"].iloc[0])

    n_pi_needed = size("sensitivity", 0.85, 0.70, 0.90)
    n_non_needed = size("specificity", 0.90, 0.80, 0.90)
    total_rows = []
    for prevalence in [0.10, 0.20, 0.30]:
        total = max(math.ceil(n_pi_needed / prevalence), math.ceil(n_non_needed / (1 - prevalence)))
        total_rows.append({"pi_prevalence_in_referred_population": prevalence,
                           "pi_required": n_pi_needed, "non_pi_required": n_non_needed,
                           "total_consecutive_participants": total})
    totals = pd.DataFrame(total_rows)
    totals.to_csv(REVIEW_DIR / "sample_size_prospective_total_by_prevalence.csv", index=False)

    def binomial_power(cohort: str, measure: str, p_null: float, p_true: float) -> tuple[int, float]:
        row = binomial.loc[
            (binomial["cohort"] == cohort) & (binomial["measure"] == measure)
            & np.isclose(binomial["null_value"], p_null) & np.isclose(binomial["true_value"], p_true)
        ].iloc[0]
        return int(row["critical_count"]), float(row["power"])

    def auc_power_of(cohort: str, auc_null: float, auc_true: float) -> float:
        row = auc_table.loc[
            (auc_table["cohort"] == cohort) & np.isclose(auc_table["null_auc"], auc_null)
            & np.isclose(auc_table["true_auc"], auc_true)
        ].iloc[0]
        return float(row["power"])

    def fisher_power_of(cohort: str, sensitivity: float, specificity: float) -> float:
        row = fisher.loc[
            (fisher["cohort"] == cohort) & np.isclose(fisher["true_sensitivity"], sensitivity)
            & np.isclose(fisher["true_specificity"], specificity)
        ].iloc[0]
        return float(row["power"])

    k, power = binomial_power("heldout", "sensitivity", 0.50, 0.85)
    fill("W1", f"Held-out: power to show sensitivity > 50% if true sensitivity is 85% (n={held['pi']} PI; needs >= k positives)",
         f"{100 * power:.0f}% (k={k})")
    k, power = binomial_power("heldout", "sensitivity", 0.70, 0.90)
    fill("W2", "Held-out: power to show sensitivity > 70% if true sensitivity is 90%", f"{100 * power:.0f}% (k={k})")
    k, power = binomial_power("heldout", "specificity", 0.70, 0.90)
    fill("W3", f"Held-out: power to show specificity > 70% if true specificity is 90% (n={held['non_pi']} non-PI)",
         f"{100 * power:.0f}% (k={k})")
    fill("W4", "Held-out: power to show ROC-AUC > 0.50 if true AUC is 0.85 / 0.90",
         f"{100 * auc_power_of('heldout', 0.50, 0.85):.0f}% / {100 * auc_power_of('heldout', 0.50, 0.90):.0f}%")
    fill("W5", "Held-out: power to show ROC-AUC > 0.70 if true AUC is 0.90",
         f"{100 * auc_power_of('heldout', 0.70, 0.90):.0f}%")
    fill("W6", "Held-out: Fisher power for a PI vs non-PI difference in positive calls, true sens/spec 75%/90% and 85%/90%",
         f"{100 * fisher_power_of('heldout', 0.75, 0.90):.0f}% / {100 * fisher_power_of('heldout', 0.85, 0.90):.0f}%")
    fill("W7", "Development: Fisher power, true sens/spec 60%/80%",
         f"{100 * fisher_power_of('development', 0.60, 0.80):.1f}%")
    k, power = binomial_power("development", "sensitivity", 0.60, 0.75)
    fill("W8", f"Development: power to show sensitivity > 60% if true sensitivity is 75% (n={dev['pi']} PI)",
         f"{100 * power:.0f}%")
    fill("W9", "Prospective: PI participants needed for lower 95% limit of sensitivity > 70% (expected 85%), 80% / 90% power",
         f"{size('sensitivity', 0.85, 0.70, 0.80)} / {size('sensitivity', 0.85, 0.70, 0.90)}")
    fill("W10", "Prospective: non-PI participants needed for lower 95% limit of specificity > 80% (expected 90%), 80% / 90% power",
         f"{size('specificity', 0.90, 0.80, 0.80)} / {size('specificity', 0.90, 0.80, 0.90)}")
    fill("W11", "Prospective: total consecutive participants at PI prevalence 10% / 20% / 30% (90% power for both)",
         " / ".join(str(int(value)) for value in totals["total_consecutive_participants"]))
    fill("W12", "Prospective: n per class for 95% CI half-width 0.10 / 0.075 / 0.05 around an expected value of 0.85",
         " / ".join(str(int(value)) for value in widths.loc[np.isclose(widths["expected_value"], 0.85), "n_required_in_class"]))
    low, high = clopper_pearson(8, 9)
    fill("W13", "Exact 95% CI for 8/9 (reference)", f"{100 * low:.1f}-{100 * high:.1f}%")
    print("[F] Precision and power analysis written.")


# %% G. Values from the main revalidation outputs
def leakage_fill_values() -> None:
    metrics_path = OUTPUT_DIR / "performance_metrics_with_95CI.csv"
    if not metrics_path.exists():
        return
    metrics = pd.read_csv(metrics_path)
    ensemble = metrics.loc[(metrics["model"] == "ensemble") & (metrics["subgroup"] == "all")]

    def metric(dataset: str, name: str, digits: int = 3, with_ci: bool = True) -> str:
        row = ensemble.loc[(ensemble["dataset"] == dataset) & (ensemble["metric"] == name)]
        if not len(row):
            return "not run"
        row = row.iloc[0]
        if not np.isfinite(row["estimate"]):
            return "not estimable"
        if with_ci and np.isfinite(row["ci_2.5"]):
            separator = " to " if row["ci_2.5"] < 0 else "-"
            return (
                f"{row['estimate']:.{digits}f} "
                f"(95% CI {row['ci_2.5']:.{digits}f}{separator}{row['ci_97.5']:.{digits}f})"
            )
        return f"{row['estimate']:.{digits}f}"

    def counts(dataset: str) -> str:
        values = {
            name: ensemble.loc[(ensemble["dataset"] == dataset) & (ensemble["metric"] == name), "estimate"]
            for name in ["tp", "fn", "tn", "fp"]
        }
        if any(not len(value) for value in values.values()):
            return "not run"
        tp, fn, tn, fp = (int(values[name].iloc[0]) for name in ["tp", "fn", "tn", "fp"])
        return f"sensitivity {tp}/{tp + fn}, specificity {tn}/{tn + fp}"

    report_path = OUTPUT_DIR / "repeat_participants_report.csv"
    if report_path.exists():
        report = pd.read_csv(report_path)
        fill("L1", "Held-out participants who also contributed a development sample, n",
             str(int((report["overlap_type"] == "development_and_heldout").sum())))
        fill("L2", "Development participants with more than one development sample, n",
             str(int((report["overlap_type"] == "repeat_within_development").sum())))
    fill("L3", "Development nested-CV OOF ROC-AUC, participant-grouped folds", metric("development_nested_oof", "roc_auc"))
    fill("L4", "Development OOF sensitivity/specificity at 0.60, participant-grouped folds", counts("development_nested_oof"))
    fill("L5", "Held-out, all participants: ROC-AUC", metric("heldout", "roc_auc"))
    fill("L6", "Held-out excluding repeat participants: counts", counts("heldout_excluding_repeat_participants"))
    fill("L7", "Held-out excluding repeat participants: ROC-AUC", metric("heldout_excluding_repeat_participants", "roc_auc"))
    fill("L8", "Held-out, model refitted without repeat participants' development samples: ROC-AUC",
         metric("heldout_strict_refit", "roc_auc"))
    fill("L9", "Held-out, strict refit: counts", counts("heldout_strict_refit"))
    fill("C1", "Calibration slope, development OOF", metric("development_nested_oof", "calibration_slope", 2))
    fill("C2", "Calibration-in-the-large, development OOF", metric("development_nested_oof", "calibration_intercept", 2))
    fill("C3", "Calibration slope, held-out", metric("heldout", "calibration_slope", 2))
    fill("C4", "Calibration-in-the-large, held-out", metric("heldout", "calibration_intercept", 2))

    lasso_metrics_path = OUTPUT_DIR / "lasso_development_oof_metrics_with_95CI.csv"
    if lasso_metrics_path.exists():
        lasso = pd.read_csv(lasso_metrics_path).set_index("metric")
        fill("L10", "Nested whole-transcriptome LASSO (selection inside folds): development OOF ROC-AUC",
             f"{lasso.loc['roc_auc', 'estimate']:.3f} (95% CI {lasso.loc['roc_auc', 'ci_2.5']:.3f}-{lasso.loc['roc_auc', 'ci_97.5']:.3f})")
    difference_path = OUTPUT_DIR / "lasso_vs_locked_oof_auc_difference.csv"
    if difference_path.exists():
        difference = pd.read_csv(difference_path).iloc[0]
        fill("L11", "ROC-AUC difference, locked features minus nested LASSO (development OOF)",
             f"{difference['difference_a_minus_b']:+.3f} (95% CI {difference['ci_2.5']:+.3f} to {difference['ci_97.5']:+.3f})")
    tuning_path = OUTPUT_DIR / "lasso_nested_cv_hyperparameters.csv"
    if tuning_path.exists():
        tuning = pd.read_csv(tuning_path)
        fill("L12", "Transcripts selected by LASSO per outer fold, median (range)",
             f"{tuning['selected_gene_n'].median():.0f} ({tuning['selected_gene_n'].min()}-{tuning['selected_gene_n'].max()})")
        fill("L13", "Candidate transcripts offered to LASSO per fold, median",
             f"{tuning['candidate_gene_n'].median():.0f}")
    stability_path = OUTPUT_DIR / "lasso_feature_selection_stability.csv"
    if stability_path.exists():
        stability = pd.read_csv(stability_path)
        every_fold = stability.loc[np.isclose(stability["selection_frequency"], 1.0)]
        fill("L14", "Transcripts selected in every outer fold: n, and n that are in a locked PrimDx set",
             f"{len(every_fold)}, of which {int(every_fold['in_any_locked_set'].sum())}")
    lasso_heldout_path = OUTPUT_DIR / "lasso_heldout_metrics_with_95CI.csv"
    if lasso_heldout_path.exists():
        heldout = pd.read_csv(lasso_heldout_path).set_index("metric")
        fill("L15", "Development-only LASSO applied once to held-out: ROC-AUC",
             f"{heldout.loc['roc_auc', 'estimate']:.3f} (95% CI {heldout.loc['roc_auc', 'ci_2.5']:.3f}-{heldout.loc['roc_auc', 'ci_97.5']:.3f})")
    features_path = OUTPUT_DIR / "locked_feature_sets.csv"
    if features_path.exists():
        fill("F1", "Unique transcripts across the three PrimDx component models, n",
             str(len(pd.read_csv(features_path))))


def write_fill_values() -> None:
    def sort_key(placeholder: str) -> tuple[str, int]:
        match = re.match(r"([A-Z]+)(\d+)", placeholder)
        return (match.group(1), int(match.group(2))) if match else (placeholder, 0)

    table = pd.DataFrame(
        [
            {"placeholder": f"[{key}]", "description": FILL[key][0], "value": FILL[key][1]}
            for key in sorted(FILL, key=sort_key)
        ]
    )
    table.to_csv(REVIEW_DIR / "manuscript_fill_in_values.csv", index=False)
    print(f"[G] {len(table)} manuscript values written to manuscript_fill_in_values.csv")


# %% Main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--power-only", action="store_true",
                        help="Run only the precision/power analysis (needs no data files).")
    arguments = parser.parse_args()
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    counts = {name: dict(values) for name, values in DEFAULT_COUNTS.items()}
    have_predictions = all(
        (OUTPUT_DIR / name).exists()
        for name in ["development_nested_oof_predictions.csv", "heldout_predictions.csv"]
    )

    if arguments.power_only or not have_predictions:
        if not arguments.power_only:
            print("[INFO] Prediction files not found; running the power analysis only.")
        power_analysis(counts)
        write_fill_values()
        return

    predictions = load_predictions()
    for cohort in ["development", "heldout"]:
        frame = predictions.loc[predictions["cohort"] == cohort]
        counts[cohort] = {"pi": int(frame["true_label"].sum()), "non_pi": int((frame["true_label"] == 0).sum())}

    clinical = load_clinical(CLINICAL_XLSX)
    clinical.to_csv(REVIEW_DIR / "clinical_annotations_harmonised.csv", index=False)
    merged = merge_clinical(predictions, clinical)
    merged.to_csv(REVIEW_DIR / "predictions_with_clinical_annotations.csv", index=False)

    steps: list[tuple[str, Callable[[], None]]] = [
        ("B genetics", lambda: genetic_analysis(merged)),
        ("C clinical status", lambda: clinical_status_analysis(merged)),
        ("D timing", lambda: timing_analysis(merged)),
        ("E comparator", lambda: comparator_analysis(merged)),
        ("F power", lambda: power_analysis(counts)),
        ("G leakage values", leakage_fill_values),
    ]
    for name, step in steps:
        step()
    write_fill_values()
    print(f"Done. Reviewer analyses saved to: {REVIEW_DIR}")


if __name__ == "__main__":
    main()
