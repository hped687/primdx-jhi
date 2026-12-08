# Outputs and where they appear in the manuscript

All paths are relative to `results/`.

## Primary analysis (`primdx_locked_revalidation_with_lasso.py`)

| File | Content | Manuscript |
|---|---|---|
| `development_nested_oof_predictions.csv` | Out-of-fold probability for every development sample (per component and ensemble) | Figures 2A, S1A; development metrics |
| `heldout_predictions.csv` | Locked-model probability for every held-out sample | Figures 2A, 2B, S1B; held-out metrics |
| `performance_metrics_with_95CI.csv` | All metrics at the 0.60 threshold with class-stratified bootstrap CIs (2,000 resamples), for each component and the ensemble; calibration slope and intercept; held-out independence sensitivity analyses | Abstract, Results, Table 2 |
| `repeat_participants_report.csv` | Participants contributing more than one sample, and development/held-out overlap | Methods (resampling unit) |
| `heldout_predictions_strict_refit.csv` | Held-out predictions after refitting without the earlier samples of repeat participants | Sensitivity analysis |
| `nested_cv_hyperparameters.csv`, `final_model_hyperparameters.csv` | Selected penalty and C per fold and for the final models | Methods |
| `lasso_*.csv` | Nested whole-transcriptome LASSO: OOF predictions and metrics, fold-wise selected genes, stability, paired AUC difference against the locked features | Results (transcript selection within CV) |
| `analysis_environment.json` | Software versions and every analysis setting | Methods |
| `locked_feature_sets.csv`, `final_model_standardised_coefficients.csv`, `model_artifacts/` | Transcript identities, coefficients and fitted models. **Confidential; do not redistribute.** | — |

## Sensitivity analyses (`sensitivity_analyses/`)

| File | Manuscript |
|---|---|
| `table_S2_smote_vs_no_smote_metrics.csv` | Table S2 |
| `smote_vs_no_smote_sample_predictions.csv` | Figure S2 |
| `table_S3_source_batch_subgroup_metrics.csv` | Table S3 |
| `table_S4_source_batch_only_benchmark.csv` | Table S4 |
| `table_S5_leave_one_group_out_metrics.csv` | Table S5 |

## Reviewer analyses (`reviewer_analyses/`)

| Files | Content |
|---|---|
| `clinical_annotations_harmonised.csv`, `clinical_merge_report.csv` | Parsed clinical record and matching report |
| `genetics_*.csv` | Performance by molecular diagnosis (Table S7) |
| `clinical_status_*.csv`, `misclassified_participants_clinical_status.csv` | Clinical status at sampling |
| `lab_timing_relative_to_rna_sample.csv` | Interval between RNA sample and laboratory panels |
| `comparator_*.csv` | Laboratory-only comparator models and incremental value of PrimDx |
| `power_*.csv`, `sample_size_prospective_*.csv` | Precision, power and prospective sample size |
| `manuscript_fill_in_values.csv` | Every value quoted in the text, keyed by the placeholder codes used during revision |

## Figures (`publication_figures/`)

`Figure2`, `Figure3`, `FigureS1`, `FigureS2` as EPS, PDF and 600-dpi TIFF, plus `figure_check_report.csv`. Figure 3 is drawn from the values in Table 3 (`FIGURE3_VALUES` in the script). Run the figure script on a computer with Arial installed for submission files.
