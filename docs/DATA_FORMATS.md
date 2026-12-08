# Input data formats

`tests/make_synthetic_data.py` writes example files in exactly these formats.

## Expression files

Both files are CSVs with **genes in rows and samples in columns**. The first column is the Ensembl gene ID. Version suffixes (`ENSG00000000003.15`) are removed on loading. When several rows share a base Ensembl ID, the row with the largest total expression across samples is kept. Any column named `Symbol`, `gene_symbol`, `gene symbol` or `gene name` is treated as an annotation column and dropped.

| File | Samples | Values |
|---|---|---|
| `pid-log2tpm-Emma-Holly.csv` | Development cohort (legacy samples, e.g. `RMHIMM2xx`, `RCHIMM1xx`, `IMMxxx`) | log2(TPM + 1) |
| `combined_expression.csv` | 500-, 600- and 700-series samples (`ID501`, `RMHIMM705`, …) | raw TPM; log2(TPM + 1) is applied by the script |

TPM matrices were produced with RNA-SeQC v2.4.2 and GENCODE v38 (see manuscript Section 4.4).

## Development metadata (`metadata.csv`)

One row per sample. The first column is the sample ID, matching the column names of the development expression file. It is read with ISO-8859-1 encoding.

| Column | Required | Values |
|---|---|---|
| `Group` | yes | `PID` (positive); `Healthy`, `Bronch` or `non-PID` (negative) |
| `Batch` | no | technical batch, used by the sensitivity analyses |
| `NCFB` | no | yes/no, used for the NCFB subgroup |

Development samples whose ID is missing from either file are dropped and listed in the log.

## Combined-expression labels and split

There is no metadata file for `combined_expression.csv`. Labels come from the numeric series of the sample ID:

| Series | Label |
|---|---|
| 500 | Healthy (non-PI) |
| 600 | Bronchiectasis (non-PI) |
| 700 | PI |

The samples listed in `HELDOUT_NUMERIC_IDS` form the held-out cohort; all other samples are added to the development cohort. `EXCLUDE_COMBINED_NUMERIC_IDS` (ID601) is removed before the split.

## Locked feature sets (`config/feature_sets.json`)

A JSON object mapping each component model to its list of Ensembl IDs. The key order is the order used throughout the analysis.

```json
{"13F": ["ENSG...", "..."], "47F": ["..."], "111F": ["..."]}
```

## Clinical record workbook (`Blood_Count_and_Drug_Info.xlsx`)

Used only by `primdx_reviewer_analyses.py`. The first row holds the headers. Sample IDs are matched to expression samples by participant number, so `RMHIMM705`, `ID705` and `705` are the same sample.

| Column header | Used for |
|---|---|
| `Sample ID` | matching |
| `Study`, `Diagnosis`, `Gender`, `Age at screening (years)` | description, comparator models |
| `Date screened` | RNA sampling date (falls back to the full blood count date if empty) |
| `Sample collection date` (×4, in order: FBC, lymphocyte subsets, B-cell phenotype, immunoglobulins) | timing analysis |
| `Haemoglobin (g/dL)`, `White blood cells`, `Neutrophils`, `Lymphocytes`, `Monocytes`, `Eosinophils`, `Basophils` | full blood count |
| `T cells`, `NK cells`, `CD4 T cells`, `CD8 T cells`, `absolute B cells`, `naïve B cells`, `memory B cells`, `switched mem B cells` | lymphocyte subsets, written as `absolute (percent%)` |
| `IgM`, `IgG`, `IgA` | immunoglobulins (`<x` is read as x/2) |
| `Identified genetic variant relevant to PID? ie. NFKB, BTK, PI3K` | molecular diagnosis (free text) |
| `C-reactive protein` | CRP |
| `Bronchiectasis` | yes/no |
| `Immunoglobulin replacement (product, dose)`, `IVIG/SCIG treatment? If so, record treatment and dose.` | immunoglobulin replacement |
| `Immunomodulatory therapy (including steroids)`, `Steriod Use? If so, record steroid and dose` | immunomodulatory therapy |
| `Prophylactic antibiotics`, `Antibiotics Use? If so, record antibiotic and dose` | antimicrobials |
| `No. infections requiring antibiotics in the last year`, `No of hospitalisations in the last year` | clinical status |

Missing columns are treated as empty and reported in the log.

A clinician-reviewed genetic classification can replace the automatic one: save `results/reviewer_analyses/genetic_status_reviewed.csv` with columns `sample_id`, `genetic_category`, `gene_reported`.
