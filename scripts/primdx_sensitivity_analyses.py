# -*- coding: utf-8 -*-
"""Supplementary robustness analyses for the locked PrimDx revalidation.

This companion script imports the primary locked-analysis script and performs:

1. A full no-SMOTE rerun using the same feature sets, tuning grid, calibration,
   held-out cohort and locked 0.60 threshold.
2. Sample-level and metric-level comparison of SMOTE versus no-SMOTE results.
3. Source/batch-aware nested cross-validation where the available group sizes
   permit joint outcome/source stratification.
4. Source/batch subgroup performance summaries.
5. Cross-validated source/batch-only benchmark models to identify whether
   technical grouping variables alone carry outcome information.
6. Leave-one-source/batch-out transfer analyses where the training partition
   contains both outcome classes and sufficient samples.

These are sensitivity analyses. They do not alter the locked primary model,
feature sets, ensemble rule or operating threshold.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PRIMARY_SCRIPT_CANDIDATES = ("primdx_locked_revalidation_with_lasso.py",)

# Add likely metadata column names here if the local files use different names.
EXTRA_GROUP_COLUMN_CANDIDATES = (
    "Site",
    "Centre",
    "Center",
    "SequencingBatch",
    "Sequencing_Batch",
    "LibraryBatch",
    "Library_Batch",
    "Plate",
    "Run",
)

MIN_GROUP_SIZE_FOR_LOGO = 3
MAX_GROUPS_PER_COLUMN_FOR_LOGO = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PrimDx no-SMOTE and source/batch sensitivity analyses."
    )
    parser.add_argument(
        "--primary-script",
        type=Path,
        default=None,
        help="Path to the primary locked-analysis Python script.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <primary OUTPUT_DIR>/sensitivity_analyses.",
    )
    parser.add_argument(
        "--skip-source-aware",
        action="store_true",
        help="Skip source/batch-aware nested cross-validation.",
    )
    parser.add_argument(
        "--skip-batch-only",
        action="store_true",
        help="Skip source/batch-only benchmark models.",
    )
    parser.add_argument(
        "--skip-logo",
        action="store_true",
        help="Skip leave-one-group-out transfer analyses.",
    )
    return parser.parse_args()


def locate_primary_script(requested: Path | None) -> Path:
    if requested is not None:
        path = requested.expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Primary script not found: {path}")
        return path

    here = Path(__file__).resolve().parent
    for name in PRIMARY_SCRIPT_CANDIDATES:
        candidate = here / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate the primary script beside this file. Use --primary-script."
    )


def load_primary_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("primdx_primary", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create an import specification for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def slugify(value: object) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(value).strip()).strip("_")
    return text.lower() or "missing"


def resolve_group_columns(
    module: ModuleType,
    dev_metadata: pd.DataFrame,
    test_metadata: pd.DataFrame,
) -> list[str]:
    candidates: list[str] = ["data_source", "series"]
    if getattr(module, "BATCH_COLUMN", None):
        candidates.append(str(module.BATCH_COLUMN))
    candidates.extend(EXTRA_GROUP_COLUMN_CANDIDATES)

    all_columns = list(dict.fromkeys([*dev_metadata.columns, *test_metadata.columns]))
    lower_to_actual = {str(column).lower(): str(column) for column in all_columns}

    resolved: list[str] = []
    for candidate in candidates:
        actual = lower_to_actual.get(str(candidate).lower())
        if actual and actual not in resolved:
            combined = pd.concat(
                [
                    dev_metadata.get(actual, pd.Series(dtype=object)),
                    test_metadata.get(actual, pd.Series(dtype=object)),
                ],
                ignore_index=True,
            )
            nonmissing = combined.dropna().astype(str).str.strip()
            if nonmissing.nunique() >= 2:
                resolved.append(actual)
    return resolved


def safe_metric_values(
    y_true: Iterable[int],
    probability: Iterable[float],
    threshold: float,
) -> dict[str, float]:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probability), dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    result = {
        "n": float(len(y)),
        "pid_n": float(np.sum(y == 1)),
        "non_pid_n": float(np.sum(y == 0)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y, pred)) if np.unique(y).size == 2 else np.nan
        ),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else np.nan,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "precision_ppv": float(precision_score(y, pred, zero_division=0)),
        "npv": float(tn / (tn + fn)) if (tn + fn) else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan,
        "average_precision": (
            float(average_precision_score(y, p)) if np.any(y == 1) else np.nan
        ),
        "mcc": float(matthews_corrcoef(y, pred)) if len(y) else np.nan,
        "brier_score": float(brier_score_loss(y, p)) if len(y) else np.nan,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }
    return result


def run_locked_analysis(
    module: ModuleType,
    dev: Any,
    test: Any,
    use_smote: bool,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    previous = bool(module.USE_SMOTE)
    module.USE_SMOTE = bool(use_smote)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        oof, fold_tuning = module.nested_oof_predictions(dev)
        # The primary script returns (predictions, tuning, coefficients).
        heldout, final_tuning, *_ = module.fit_final_and_predict_test(
            dev, test, output_dir
        )
        metrics = module.compile_metrics(oof, heldout)
    finally:
        module.USE_SMOTE = previous
    return oof, heldout, metrics, fold_tuning, final_tuning


def metric_comparison(
    smote_metrics: pd.DataFrame,
    no_smote_metrics: pd.DataFrame,
) -> pd.DataFrame:
    key = ["dataset", "model", "subgroup", "metric"]
    left = smote_metrics[key + ["estimate", "ci_2.5", "ci_97.5"]].rename(
        columns={
            "estimate": "smote_estimate",
            "ci_2.5": "smote_ci_2.5",
            "ci_97.5": "smote_ci_97.5",
        }
    )
    right = no_smote_metrics[key + ["estimate", "ci_2.5", "ci_97.5"]].rename(
        columns={
            "estimate": "no_smote_estimate",
            "ci_2.5": "no_smote_ci_2.5",
            "ci_97.5": "no_smote_ci_97.5",
        }
    )
    result = left.merge(right, on=key, how="outer", validate="one_to_one")
    result["difference_no_smote_minus_smote"] = (
        result["no_smote_estimate"] - result["smote_estimate"]
    )
    result["absolute_difference"] = result[
        "difference_no_smote_minus_smote"
    ].abs()
    return result


def sample_probability_comparison(
    smote: pd.DataFrame,
    no_smote: pd.DataFrame,
    dataset: str,
    threshold: float,
) -> pd.DataFrame:
    columns = ["sample_id", "true_label", "clinical_group", "ensemble_probability"]
    left = smote[columns].rename(
        columns={"ensemble_probability": "smote_probability"}
    )
    right = no_smote[columns].rename(
        columns={
            "true_label": "true_label_no_smote",
            "clinical_group": "clinical_group_no_smote",
            "ensemble_probability": "no_smote_probability",
        }
    )
    merged = left.merge(right, on="sample_id", how="inner", validate="one_to_one")
    if not np.array_equal(merged["true_label"], merged["true_label_no_smote"]):
        raise ValueError(f"Outcome mismatch in {dataset} SMOTE comparison.")
    merged.insert(0, "dataset", dataset)
    merged["probability_difference_no_smote_minus_smote"] = (
        merged["no_smote_probability"] - merged["smote_probability"]
    )
    merged["absolute_probability_difference"] = merged[
        "probability_difference_no_smote_minus_smote"
    ].abs()
    merged["smote_prediction"] = (
        merged["smote_probability"] >= threshold
    ).astype(int)
    merged["no_smote_prediction"] = (
        merged["no_smote_probability"] >= threshold
    ).astype(int)
    merged["classification_changed"] = (
        merged["smote_prediction"] != merged["no_smote_prediction"]
    )
    return merged.drop(columns=["true_label_no_smote", "clinical_group_no_smote"])


def plot_probability_agreement(comparison: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(7, 6))
    plt.scatter(
        comparison["smote_probability"],
        comparison["no_smote_probability"],
        alpha=0.8,
    )
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.axvline(0.60, linestyle=":", linewidth=1)
    plt.axhline(0.60, linestyle=":", linewidth=1)
    plt.xlabel("Probability with SMOTE")
    plt.ylabel("Probability without SMOTE")
    plt.title("PrimDx probability agreement: SMOTE sensitivity analysis")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def build_source_aware_strata(
    module: ModuleType,
    dev: Any,
    group_column: str,
) -> tuple[np.ndarray, str]:
    group = (
        dev.metadata[group_column]
        .fillna("Missing")
        .astype(str)
        .str.strip()
        .replace("", "Missing")
    )
    clinical = dev.metadata[module.LABEL_COLUMN].astype(str).str.strip()
    candidates = [
        (clinical + "|" + group, "clinical_group_x_technical_group"),
        (pd.Series(dev.y, index=dev.metadata.index).astype(str) + "|" + group,
         "binary_outcome_x_technical_group"),
    ]
    for values, label in candidates:
        counts = values.value_counts()
        if len(counts) >= 2 and int(counts.min()) >= module.OUTER_FOLDS:
            return values.to_numpy(), label
    return dev.split_strata.copy(), "fallback_to_primary_strata"


def run_source_aware_cv(
    module: ModuleType,
    dev: Any,
    group_column: str,
    use_smote: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strata, strategy = build_source_aware_strata(module, dev, group_column)
    dev_copy = replace(dev, split_strata=strata)
    previous = bool(module.USE_SMOTE)
    module.USE_SMOTE = bool(use_smote)
    try:
        oof, tuning = module.nested_oof_predictions(dev_copy)
    finally:
        module.USE_SMOTE = previous

    metrics = module.bootstrap_intervals(
        y_true=dev.y,
        probability=oof["ensemble_probability"].to_numpy(),
        threshold=module.LOCKED_THRESHOLD,
        seed=module.RANDOM_STATE + 7100,
    )
    metrics.insert(0, "stratification_strategy", strategy)
    metrics.insert(0, "group_column", group_column)
    metrics.insert(0, "model", "ensemble")
    metrics.insert(0, "dataset", "development_source_aware_oof")
    oof["source_aware_group_column"] = group_column
    oof["source_aware_stratification_strategy"] = strategy
    return oof, tuning, metrics


def subgroup_metric_table(
    frames: dict[str, pd.DataFrame],
    group_columns: list[str],
    threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset, frame in frames.items():
        for column in group_columns:
            if column not in frame.columns:
                continue
            values = frame[column].fillna("Missing").astype(str).str.strip().replace("", "Missing")
            for group_value, index in values.groupby(values).groups.items():
                subset = frame.loc[index]
                metrics = safe_metric_values(
                    subset["true_label"], subset["ensemble_probability"], threshold
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "group_column": column,
                        "group_value": group_value,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def batch_only_oof(
    module: ModuleType,
    dev: Any,
    group_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_predictions: list[pd.DataFrame] = []
    all_metrics: list[pd.DataFrame] = []

    for column in group_columns:
        if column not in dev.metadata.columns:
            continue
        X = pd.DataFrame(
            {
                column: dev.metadata[column]
                .fillna("Missing")
                .astype(str)
                .str.strip()
                .replace("", "Missing")
            },
            index=dev.metadata.index,
        )
        if X[column].nunique() < 2:
            continue

        n_outer = module.safe_n_splits(dev.split_strata, module.OUTER_FOLDS)
        outer_cv = StratifiedKFold(
            n_splits=n_outer,
            shuffle=True,
            random_state=module.RANDOM_STATE + 7200,
        )
        probabilities = np.full(len(dev.y), np.nan, dtype=float)
        folds = np.full(len(dev.y), -1, dtype=int)

        for fold, (train_idx, valid_idx) in enumerate(
            outer_cv.split(np.zeros(len(dev.y)), dev.split_strata), start=1
        ):
            model = Pipeline(
                [
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    (
                        "lr",
                        LogisticRegression(
                            solver="liblinear",
                            class_weight="balanced",
                            max_iter=10000,
                            random_state=module.RANDOM_STATE + fold,
                        ),
                    ),
                ]
            )
            model.fit(X.iloc[train_idx], dev.y[train_idx])
            probabilities[valid_idx] = model.predict_proba(X.iloc[valid_idx])[:, 1]
            folds[valid_idx] = fold

        prediction_frame = pd.DataFrame(
            {
                "sample_id": dev.sample_ids,
                "true_label": dev.y,
                "technical_variable": column,
                "technical_group": X[column].to_numpy(),
                "outer_fold": folds,
                "batch_only_probability": probabilities,
            }
        )
        all_predictions.append(prediction_frame)

        metrics = module.bootstrap_intervals(
            y_true=dev.y,
            probability=probabilities,
            threshold=0.50,
            seed=module.RANDOM_STATE + 7300 + len(all_metrics),
        )
        metrics.insert(0, "technical_variable", column)
        metrics.insert(0, "model", "technical_group_only_logistic_regression")
        metrics.insert(0, "dataset", "development_nested_oof")
        all_metrics.append(metrics)

    predictions = (
        pd.concat(all_predictions, ignore_index=True)
        if all_predictions
        else pd.DataFrame()
    )
    metrics = (
        pd.concat(all_metrics, ignore_index=True)
        if all_metrics
        else pd.DataFrame()
    )
    return predictions, metrics


def leave_one_group_out(
    module: ModuleType,
    dev: Any,
    group_columns: list[str],
    use_smote: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_blocks: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []

    previous = bool(module.USE_SMOTE)
    module.USE_SMOTE = bool(use_smote)
    try:
        for column in group_columns:
            if column not in dev.metadata.columns:
                continue
            groups = (
                dev.metadata[column]
                .fillna("Missing")
                .astype(str)
                .str.strip()
                .replace("", "Missing")
            )
            counts = groups.value_counts()
            if len(counts) < 2:
                continue
            if len(counts) > MAX_GROUPS_PER_COLUMN_FOR_LOGO:
                status_rows.append(
                    {
                        "group_column": column,
                        "group_value": "ALL",
                        "status": "skipped_too_many_groups",
                        "detail": f"{len(counts)} groups exceeds limit {MAX_GROUPS_PER_COLUMN_FOR_LOGO}",
                    }
                )
                continue

            for group_value, group_n in counts.items():
                if int(group_n) < MIN_GROUP_SIZE_FOR_LOGO:
                    status_rows.append(
                        {
                            "group_column": column,
                            "group_value": group_value,
                            "status": "skipped_small_test_group",
                            "detail": f"n={int(group_n)}",
                        }
                    )
                    continue

                test_mask = groups.eq(group_value).to_numpy()
                train_mask = ~test_mask
                y_train = dev.y[train_mask]
                if np.unique(y_train).size != 2:
                    status_rows.append(
                        {
                            "group_column": column,
                            "group_value": group_value,
                            "status": "skipped_training_one_class",
                            "detail": "Training partition did not contain both outcome classes.",
                        }
                    )
                    continue
                if pd.Series(y_train).value_counts().min() < 3:
                    status_rows.append(
                        {
                            "group_column": column,
                            "group_value": group_value,
                            "status": "skipped_insufficient_training_class_count",
                            "detail": "Minimum training class count was below 3.",
                        }
                    )
                    continue

                probability_by_model: dict[str, np.ndarray] = {}
                try:
                    for feature_name, genes in module.FEATURE_SETS.items():
                        fitted, _, _ = module.fit_tuned_calibrated_model(
                            X_train=dev.expression.loc[train_mask, genes],
                            y_train=y_train,
                            strata_train=dev.split_strata[train_mask],
                            seed=module.RANDOM_STATE + 7400,
                        )
                        probability_by_model[feature_name] = fitted.predict_proba(
                            dev.expression.loc[test_mask, genes]
                        )[:, 1]
                except Exception as exc:  # report rather than silently fail
                    status_rows.append(
                        {
                            "group_column": column,
                            "group_value": group_value,
                            "status": "fit_failed",
                            "detail": repr(exc),
                        }
                    )
                    continue

                ensemble = np.mean(
                    np.column_stack(list(probability_by_model.values())), axis=1
                )
                block = pd.DataFrame(
                    {
                        "sample_id": dev.sample_ids[test_mask],
                        "true_label": dev.y[test_mask],
                        "group_column": column,
                        "left_out_group": group_value,
                        "ensemble_probability": ensemble,
                    }
                )
                for feature_name, values in probability_by_model.items():
                    block[f"prob_{feature_name}"] = values
                prediction_blocks.append(block)

                metrics = safe_metric_values(
                    block["true_label"],
                    block["ensemble_probability"],
                    module.LOCKED_THRESHOLD,
                )
                metric_rows.append(
                    {
                        "group_column": column,
                        "left_out_group": group_value,
                        "train_n": int(train_mask.sum()),
                        "test_n": int(test_mask.sum()),
                        **metrics,
                    }
                )
                status_rows.append(
                    {
                        "group_column": column,
                        "group_value": group_value,
                        "status": "completed",
                        "detail": "",
                    }
                )
    finally:
        module.USE_SMOTE = previous

    predictions = (
        pd.concat(prediction_blocks, ignore_index=True)
        if prediction_blocks
        else pd.DataFrame()
    )
    return predictions, pd.DataFrame(metric_rows), pd.DataFrame(status_rows)


def write_summary(
    output_path: Path,
    comparison: pd.DataFrame,
    sample_comparison: pd.DataFrame,
    group_columns: list[str],
    source_aware_metrics: pd.DataFrame,
    batch_only_metrics: pd.DataFrame,
    logo_metrics: pd.DataFrame,
) -> None:
    selected_metrics = {"accuracy", "sensitivity", "specificity", "roc_auc", "brier_score"}
    view = comparison[
        comparison["model"].eq("ensemble")
        & comparison["subgroup"].eq("all")
        & comparison["metric"].isin(selected_metrics)
    ].copy()

    lines = [
        "# PrimDx supplementary sensitivity-analysis summary",
        "",
        "## Analyses generated",
        "",
        "- Full nested-CV and held-out rerun without SMOTE.",
        "- SMOTE versus no-SMOTE metric and sample-level probability comparison.",
        "- Source/batch-aware nested cross-validation where feasible.",
        "- Source/batch subgroup summaries.",
        "- Source/batch-only benchmark models.",
        "- Leave-one-source/batch-out transfer analyses where feasible.",
        "",
        f"Technical grouping variables detected: {', '.join(group_columns) or 'none'}.",
        "",
        "## SMOTE versus no-SMOTE",
        "",
    ]
    if len(view):
        lines.append("```text")
        lines.append(view.to_string(index=False))
        lines.append("```")
    else:
        lines.append("No comparison rows were produced.")
    lines.extend(
        [
            "",
            f"Sample-level classification changes: {int(sample_comparison['classification_changed'].sum())} "
            f"of {len(sample_comparison)} predictions across development and held-out datasets.",
            "",
            "## Source/batch checks",
            "",
            f"Source-aware metric rows: {len(source_aware_metrics)}.",
            f"Technical-group-only benchmark metric rows: {len(batch_only_metrics)}.",
            f"Completed leave-one-group-out metric rows: {len(logo_metrics)}.",
            "",
            "Interpret these analyses as diagnostics for robustness and potential confounding. "
            "They do not establish absence of batch effects, particularly when outcome and source "
            "are strongly associated or when groups are small.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    primary_path = locate_primary_script(args.primary_script)
    module = load_primary_module(primary_path)
    module.require_feature_sets()

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else Path(module.OUTPUT_DIR) / "sensitivity_analyses"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Primary script: {primary_path}")
    print(f"Sensitivity output: {output_dir}")

    legacy_dev = module.load_development_cohort(
        module.DEVELOPMENT_EXPRESSION_CSV,
        module.DEVELOPMENT_METADATA_CSV,
    )
    supplemental_dev, heldout = module.load_and_split_combined_expression(
        module.COMBINED_EXPRESSION_CSV
    )
    dev = module.combine_development_cohorts(legacy_dev, supplemental_dev)
    module.validate_locked_inputs(dev, heldout)

    group_columns = resolve_group_columns(module, dev.metadata, heldout.metadata)
    print(f"Detected source/batch variables: {group_columns}")

    print("\nRunning primary-SMOTE analysis for direct comparison...")
    smote_oof, smote_test, smote_metrics, smote_fold_tuning, smote_final_tuning = (
        run_locked_analysis(
            module,
            dev,
            heldout,
            use_smote=True,
            output_dir=output_dir / "with_smote",
        )
    )

    print("\nRunning no-SMOTE sensitivity analysis...")
    no_oof, no_test, no_metrics, no_fold_tuning, no_final_tuning = run_locked_analysis(
        module,
        dev,
        heldout,
        use_smote=False,
        output_dir=output_dir / "without_smote",
    )

    smote_oof.to_csv(output_dir / "with_smote_development_oof_predictions.csv", index=False)
    smote_test.to_csv(output_dir / "with_smote_heldout_predictions.csv", index=False)
    smote_metrics.to_csv(output_dir / "with_smote_metrics_with_95CI.csv", index=False)
    smote_fold_tuning.to_csv(output_dir / "with_smote_nested_tuning.csv", index=False)
    smote_final_tuning.to_csv(output_dir / "with_smote_final_tuning.csv", index=False)

    no_oof.to_csv(output_dir / "no_smote_development_oof_predictions.csv", index=False)
    no_test.to_csv(output_dir / "no_smote_heldout_predictions.csv", index=False)
    no_metrics.to_csv(output_dir / "no_smote_metrics_with_95CI.csv", index=False)
    no_fold_tuning.to_csv(output_dir / "no_smote_nested_tuning.csv", index=False)
    no_final_tuning.to_csv(output_dir / "no_smote_final_tuning.csv", index=False)

    comparison = metric_comparison(smote_metrics, no_metrics)
    comparison.to_csv(output_dir / "table_S2_smote_vs_no_smote_metrics.csv", index=False)

    development_comparison = sample_probability_comparison(
        smote_oof, no_oof, "development_nested_oof", module.LOCKED_THRESHOLD
    )
    heldout_comparison = sample_probability_comparison(
        smote_test, no_test, "heldout", module.LOCKED_THRESHOLD
    )
    sample_comparison = pd.concat(
        [development_comparison, heldout_comparison], ignore_index=True
    )
    sample_comparison.to_csv(
        output_dir / "smote_vs_no_smote_sample_predictions.csv", index=False
    )
    plot_probability_agreement(
        sample_comparison,
        output_dir / "figure_S1_smote_probability_agreement.png",
    )

    subgroup_frames = {
        "development_with_smote_oof": smote_oof,
        "development_no_smote_oof": no_oof,
        "heldout_with_smote": smote_test,
        "heldout_no_smote": no_test,
    }
    subgroup_metrics = subgroup_metric_table(
        subgroup_frames,
        group_columns,
        module.LOCKED_THRESHOLD,
    )
    subgroup_metrics.to_csv(
        output_dir / "table_S3_source_batch_subgroup_metrics.csv", index=False
    )

    source_aware_metrics_blocks: list[pd.DataFrame] = []
    source_aware_predictions_blocks: list[pd.DataFrame] = []
    source_aware_tuning_blocks: list[pd.DataFrame] = []
    if not args.skip_source_aware:
        for column in group_columns:
            if column not in dev.metadata.columns:
                continue
            print(f"\nRunning source-aware nested CV for {column}...")
            source_oof, source_tuning, source_metrics = run_source_aware_cv(
                module, dev, column, use_smote=True
            )
            source_aware_predictions_blocks.append(source_oof)
            source_tuning.insert(0, "group_column", column)
            source_aware_tuning_blocks.append(source_tuning)
            source_aware_metrics_blocks.append(source_metrics)

    source_aware_predictions = (
        pd.concat(source_aware_predictions_blocks, ignore_index=True)
        if source_aware_predictions_blocks
        else pd.DataFrame()
    )
    source_aware_tuning = (
        pd.concat(source_aware_tuning_blocks, ignore_index=True)
        if source_aware_tuning_blocks
        else pd.DataFrame()
    )
    source_aware_metrics = (
        pd.concat(source_aware_metrics_blocks, ignore_index=True)
        if source_aware_metrics_blocks
        else pd.DataFrame()
    )
    source_aware_predictions.to_csv(
        output_dir / "source_aware_development_oof_predictions.csv", index=False
    )
    source_aware_tuning.to_csv(
        output_dir / "source_aware_nested_tuning.csv", index=False
    )
    source_aware_metrics.to_csv(
        output_dir / "source_aware_metrics_with_95CI.csv", index=False
    )

    if args.skip_batch_only:
        batch_only_predictions = pd.DataFrame()
        batch_only_metrics = pd.DataFrame()
    else:
        print("\nRunning source/batch-only benchmark models...")
        batch_only_predictions, batch_only_metrics = batch_only_oof(
            module, dev, group_columns
        )
    batch_only_predictions.to_csv(
        output_dir / "source_batch_only_oof_predictions.csv", index=False
    )
    batch_only_metrics.to_csv(
        output_dir / "table_S4_source_batch_only_benchmark.csv", index=False
    )

    if args.skip_logo:
        logo_predictions = pd.DataFrame()
        logo_metrics = pd.DataFrame()
        logo_status = pd.DataFrame()
    else:
        print("\nRunning leave-one-source/batch-out analyses where feasible...")
        logo_predictions, logo_metrics, logo_status = leave_one_group_out(
            module, dev, group_columns, use_smote=True
        )
    logo_predictions.to_csv(
        output_dir / "leave_one_group_out_predictions.csv", index=False
    )
    logo_metrics.to_csv(
        output_dir / "table_S5_leave_one_group_out_metrics.csv", index=False
    )
    logo_status.to_csv(
        output_dir / "leave_one_group_out_status.csv", index=False
    )

    configuration = {
        "primary_script": str(primary_path),
        "output_dir": str(output_dir),
        "locked_threshold": module.LOCKED_THRESHOLD,
        "smote_k_neighbors": module.SMOTE_K_NEIGHBORS,
        "group_columns": group_columns,
        "minimum_logo_group_size": MIN_GROUP_SIZE_FOR_LOGO,
        "maximum_logo_groups_per_column": MAX_GROUPS_PER_COLUMN_FOR_LOGO,
        "notes": (
            "Sensitivity analyses do not alter the locked primary model. "
            "Source-aware CV falls back to the primary strata when joint strata are too sparse."
        ),
    }
    (output_dir / "sensitivity_analysis_configuration.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )

    write_summary(
        output_dir / "supplementary_sensitivity_summary.md",
        comparison,
        sample_comparison,
        group_columns,
        source_aware_metrics,
        batch_only_metrics,
        logo_metrics,
    )

    print(f"\nDone. Sensitivity results saved to: {output_dir}")


if __name__ == "__main__":
    main()
