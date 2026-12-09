# PrimDx: analysis, training and evaluation code

Code for the analyses in:

> Pedersen HG, Saeedizadeh N, *et al.* **Clinical Evaluation of PrimDx, a Blood Transcriptomic Classifier for Primary Immunodeficiency.** *Journal of Human Immunity* (2026). DOI: 10.5281/zenodo.24989513

Archived release: `[Zenodo DOI to be added]`

This repository holds everything needed to reproduce the figures, tables and performance metrics in the manuscript from the controlled-access data. That covers preprocessing, model training, nested cross-validation, held-out evaluation, and the sensitivity and reviewer analyses. It does **not** contain participant data, the identities of the PrimDx transcripts, the trained model parameters or the PrimDx production software (see [What is not included](#what-is-not-included)).

## Contents

| Path | What it does |
|---|---|
| `scripts/primdx_locked_revalidation_with_lasso.py` | **Primary analysis.** Loads and preprocesses expression data, builds the development and held-out cohorts, runs participant-grouped nested 5-fold CV, fits the final locked models on the development cohort, evaluates them once on the held-out cohort, computes all metrics with bootstrap 95% CIs, and runs the exploratory nested whole-transcriptome LASSO. |
| `scripts/primdx_sensitivity_analyses.py` | Robustness analyses: no-SMOTE rerun, SMOTE vs no-SMOTE comparison, source/batch-aware CV, batch-only benchmark models, leave-one-source/batch-out. |
| `scripts/primdx_reviewer_analyses.py` | Clinical-record analyses: molecular diagnosis, clinical status at sampling, laboratory timing, laboratory-only comparator models, precision/power and prospective sample size. Never refits PrimDx. |
| `scripts/primdx_publication_figures.py` | Builds Figures 2, 3, S1 and S2 from the saved outputs. Never refits or re-thresholds. |
| `config/feature_sets.example.json` | Format of the locked feature-set file (placeholder IDs only). |
| `tests/make_synthetic_data.py`, `tests/run_synthetic.sh` | Synthetic data in the exact input formats, and an end-to-end run on it. |
| `docs/DATA_FORMATS.md` | Input file layouts and column names. |
| `docs/OUTPUTS.md` | Which output file underlies which figure, table and reported value. |

## Model in brief

PrimDx averages three calibrated logistic-regression models (component models `13F`, `47F` and `111F`, named by number of transcripts; 156 unique transcripts in total). Within each component: log2(TPM + 1) → standardisation on training data → SMOTE (k = 1) → penalised logistic regression (L1 or L2, C ∈ {0.01, 0.1, 1, 10, 100}, tuned by inner-CV ROC-AUC) → sigmoid (Platt) calibration with 3-fold CV. The PrimDx probability is the unweighted mean of the three calibrated probabilities. A probability ≥ 0.60 (prespecified) is classified as PI. All resampling is grouped by participant. The random seed is fixed (42).

## Installation

Python 3.12. The manuscript used the versions pinned in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Check the installation without data

```bash
bash tests/run_synthetic.sh           # all four scripts, about 10 minutes
bash tests/run_synthetic.sh --quick   # skips LASSO and sensitivity analyses
```

This writes random data with an artificial group difference to a temporary folder and runs the full pipeline on it. The numbers it produces mean nothing; it only shows that the code runs and what the outputs look like.

## Reproducing the manuscript results

### 1. Obtain the data

The RNA-sequencing data and participant-level metadata are available under controlled access from the European Genome-phenome Archive (EGA), accession `[EGAS to be added]`. Access is granted by the PrimDx Data Access Committee to researchers with appropriate ethics approval and a signed data access agreement.

Approved researchers receive the files listed below, including `feature_sets.json`, which contains the locked transcript identities.

### 2. Put the files in place

```
data/pid-log2tpm-2.csv                 development expression, log2(TPM+1), genes x samples
data/metadata.csv                      development metadata (column "Group")
data/combined_expression.csv           500/600/700-series expression, raw TPM, genes x samples
data/Blood_Count_and_Drug_Info.xlsx    clinical record workbook (reviewer analyses only)
config/feature_sets.json               locked feature sets
```

`data/`, `results/` and `config/feature_sets.json` are excluded by `.gitignore`. Any path can be set instead with environment variables: `PRIMDX_BASE_DIR`, `PRIMDX_DEVELOPMENT_EXPRESSION_CSV`, `PRIMDX_DEVELOPMENT_METADATA_CSV`, `PRIMDX_COMBINED_EXPRESSION_CSV`, `PRIMDX_CLINICAL_XLSX`, `PRIMDX_FEATURE_SETS_FILE`, `PRIMDX_OUTPUT_DIR`.

### 3. Run

From the `scripts/` folder, in this order:

```bash
cd scripts
python primdx_locked_validation_with_lasso.py   # primary analysis + LASSO
python primdx_sensitivity_analyses.py             # needed for Figure S2 and Tables S2-S5
python primdx_reviewer_analyses.py                # clinical-record analyses
python primdx_publication_figures.py              # Figures 2, 3, S1, S2
```

Results are written to `results/`. See `docs/OUTPUTS.md` for the file behind each figure and table.

### Retraining and comparing

`primdx_locked_revalidation_with_lasso.py` contains the complete training procedure. To retrain on the controlled data and compare with the published model, run it as above and compare `results/heldout_predictions.csv` and `results/development_nested_oof_predictions.csv` with the per-sample PrimDx scores in the Zenodo deposit. The key settings (folds, seed, threshold, SMOTE, tuning grid, held-out IDs, QC exclusion, repeat-sample handling) are constants at the top of the script, and each run records them in `results/analysis_environment.json`.

Repeated samples from the same participant are mapped in `PARTICIPANT_ALIASES` and kept in the same fold (`REPEAT_SAMPLE_POLICY = "group"`). `"ignore"` treats every sample as independent.

## What is not included

Under the journal's commercial-software provision, the following are proprietary to Immunosis Pty Ltd and are not in this repository:

- **Trained model parameters** (fitted coefficients, scaler statistics, calibration maps). Running the code produces your own fitted models in `results/model_artifacts/`; these are not the production PrimDx models.
- **The PrimDx production implementation.**
- **Transcript identities.** These are provided to approved researchers with the controlled-access data.

Academic researchers can request the locked PrimDx classifier for non-commercial use under a material transfer or licence agreement: contact holly.pedersen@immunosis.com.

**Do not commit or redistribute the contents of `results/`.** A run writes files that reveal the transcript identities and fitted coefficients (for example `locked_feature_sets.csv`, `final_model_standardised_coefficients.csv` and `model_artifacts/`), and participant-level predictions.

## Citation

If you use this code, please cite the article above and the archived release (see `CITATION.cff`).

## Licence

MIT License

Copyright (c) 2026 Immunosis Pty Ltd

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


## Contact

Holly Pedersen, Immunosis Pty Ltd: holly.pedersen@immunosis.com
