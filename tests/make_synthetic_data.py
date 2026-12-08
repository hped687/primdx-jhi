# -*- coding: utf-8 -*-
"""Write a small synthetic dataset in the exact input formats the scripts expect.

The values are random numbers with an artificial group difference. They are not
derived from study data and the synthetic "genes" are not the PrimDx
transcripts. The purpose is to let anyone check that the code runs end to end,
and to show the input formats, without access to the controlled data.

    python tests/make_synthetic_data.py --out /tmp/primdx_synthetic

writes, inside --out:
    data/pid-log2tpm-Emma-Holly.csv        legacy development expression, log2(TPM+1)
    data/metadata.csv                      legacy development metadata
    data/combined_expression.csv           500/600/700-series expression, raw TPM
    data/Blood_Count_and_Drug_Info.xlsx    clinical record workbook
    config/feature_sets.json               synthetic stand-in for the locked feature sets
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook

N_GENES = 400
RNG = np.random.default_rng(20261209)

# Same series structure and held-out IDs as the primary script.
HELDOUT = {
    502, 505, 506, 507,
    614, 615, 617, 618, 619, 620, 621, 622, 623, 624, 625, 627, 628, 630,
    705, 706, 707, 708, 709, 710, 712, 713, 715,
}
COMBINED_NUMBERS = (
    [501, 502, 503, 504, 505, 506, 507]
    + list(range(601, 631))
    + list(range(701, 716))
)


def gene_ids() -> list[str]:
    return [f"ENSG9{index:010d}" for index in range(N_GENES)]


def legacy_design() -> pd.DataFrame:
    rows = []
    # PI participants, including the first samples of the repeat participants
    # named in PARTICIPANT_ALIASES (RMHIMM204, 208, 212, 215, 219, 220, IMM002).
    for number in range(201, 236):
        rows.append(("RMHIMM%d" % number, "PID", "RMH", "B1"))
    for number in range(1, 6):
        rows.append(("IMM%03d" % number, "PID", "RMH", "B2"))
    for number in range(100, 136):
        rows.append(("RCHIMM%d" % number, "Healthy", "RCH", "B1" if number % 2 else "B2"))
    for number in range(300, 308):
        rows.append(("RCHIMM%d" % number, "Bronch", "RCH", "B2"))
    return pd.DataFrame(rows, columns=["sample_id", "Group", "Study", "Batch"])


def combined_group(number: int) -> str:
    return {5: "Healthy", 6: "Bronch", 7: "PID"}[number // 100]


def expression(groups: list[str], genes: list[str], signal_genes: list[str]) -> np.ndarray:
    """Genes x samples matrix of log2(TPM + 1) values with a PI shift."""
    base = RNG.normal(4.0, 1.5, size=(len(genes), 1))
    values = base + RNG.normal(0, 0.8, size=(len(genes), len(groups)))
    is_pi = np.array([group == "PID" for group in groups])
    signal_rows = [genes.index(gene) for gene in signal_genes]
    direction = RNG.choice([-1.0, 1.0], size=len(signal_rows))
    for row, sign in zip(signal_rows, direction):
        values[row, is_pi] += sign * RNG.uniform(0.4, 1.2)
    return np.clip(values, 0, None)


def write_clinical(path: Path, samples: list[tuple[str, str]]) -> None:
    header = [
        "Study", "Sample ID", "Diagnosis", "Duplicate?", "Gender",
        "Age at screening (years)", "Date screened",
        "Sample collection date", "Haemoglobin (g/dL)", "White blood cells",
        "Neutrophils", "Lymphocytes", "Monocytes", "Eosinophils", "Basophils",
        "Sample collection date", "T cells", "NK cells", "CD4 T cells", "CD8 T cells",
        "Sample collection date", "absolute B cells", "naïve B cells", "memory B cells",
        "switched mem B cells",
        "Sample collection date", "IgM", "IgG", "IgA",
        "Identified genetic variant relevant to PID? ie. NFKB, BTK, PI3K",
        "Steriod Use? If so, record steroid and dose",
        "IVIG/SCIG treatment? If so, record treatment and dose.",
        "Antibiotics Use? If so, record antibiotic and dose",
        "Bronchiectasis",
        "No. infections requiring antibiotics in the last year",
        "No of hospitalisations in the last year",
        "Immunoglobulin replacement (product, dose)",
        "Immunomodulatory therapy (including steroids)",
        "Prophylactic antibiotics", "C-reactive protein",
    ]
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(header)
    genetics_options = ["", "Nil identified", "NFKB1 variant", "TACI VUS", "BTK"]
    for sample_id, group in samples:
        pi = group == "PID"
        visit = date(2024, 1, 1) + timedelta(days=int(RNG.integers(0, 600)))

        def lab_date() -> date:
            return visit + timedelta(days=int(RNG.integers(-120, 120)))

        def abs_pct(mean: float) -> str:
            return f"{max(RNG.normal(mean, mean / 3), 0.01):.2f} ({RNG.uniform(5, 80):.0f}%)"

        row = [
            "RMH" if sample_id.startswith(("RMH", "IMM", "ID7")) else "RCH",
            sample_id,
            {"PID": "CVID", "Bronch": "Non-CF bronchiectasis", "Healthy": "Healthy"}[group],
            "",
            "M" if RNG.random() < 0.5 else "F",
            int(RNG.integers(18, 80)),
            visit,
            lab_date(),
            round(RNG.normal(13, 1.5), 1),
            round(RNG.normal(7 if pi else 8, 2), 1),
            round(RNG.normal(4.5, 1.5), 2),
            round(RNG.normal(1.5 if pi else 2.0, 0.5), 2),
            round(RNG.normal(0.6, 0.2), 2),
            round(RNG.normal(0.2, 0.1), 2),
            round(abs(RNG.normal(0.05, 0.02)), 2),
            lab_date() if pi else None,
            abs_pct(1.2) if pi else None,
            abs_pct(0.2) if pi else None,
            abs_pct(0.7) if pi else None,
            abs_pct(0.4) if pi else None,
            lab_date() if pi else None,
            abs_pct(0.15) if pi else None,
            abs_pct(0.1) if pi else None,
            abs_pct(0.05) if pi else None,
            abs_pct(0.03) if pi else None,
            lab_date() if pi else None,
            round(RNG.uniform(0.1, 1.5), 2) if pi else None,
            round(RNG.uniform(3, 12), 1) if pi else None,
            "<0.1" if pi and RNG.random() < 0.3 else (round(RNG.uniform(0.2, 3), 2) if pi else None),
            RNG.choice(genetics_options) if pi else "",
            "No",
            "Privigen 30 g monthly" if pi and RNG.random() < 0.7 else "No",
            "Azithromycin 250 mg" if RNG.random() < 0.4 else "No",
            "Yes" if group != "Healthy" else "No",
            int(RNG.integers(0, 6)),
            int(RNG.integers(0, 3)),
            "",
            "prednisolone 5 mg" if RNG.random() < 0.15 else "No",
            "",
            f"{RNG.uniform(0.5, 30):.1f}" if RNG.random() < 0.8 else "<1",
        ]
        sheet.append(row)
    workbook.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    data_dir = arguments.out / "data"
    config_dir = arguments.out / "config"
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    genes = gene_ids()
    feature_sets = {
        "13F": genes[:13],
        "47F": genes[:5] + genes[20:62],
        "111F": genes[5:10] + genes[60:166],
    }
    (config_dir / "feature_sets.json").write_text(json.dumps(feature_sets, indent=2), encoding="utf-8")
    signal = sorted(set(genes[:40]) | set(genes[60:90]) | set(genes[300:320]))

    legacy = legacy_design()
    legacy_matrix = expression(legacy["Group"].tolist(), genes, signal)
    legacy_frame = pd.DataFrame(legacy_matrix, index=[f"{g}.{i % 20 + 1}" for i, g in enumerate(genes)],
                                columns=legacy["sample_id"])
    legacy_frame.index.name = "Gene ID"
    legacy_frame.to_csv(data_dir / "pid-log2tpm-Emma-Holly.csv")
    legacy.set_index("sample_id").rename_axis("Sample ID").to_csv(data_dir / "metadata.csv")

    combined_ids = [f"ID{number}" for number in COMBINED_NUMBERS]
    combined_groups = [combined_group(number) for number in COMBINED_NUMBERS]
    combined_log = expression(combined_groups, genes, signal)
    combined_tpm = pd.DataFrame(np.power(2.0, combined_log) - 1.0, index=genes, columns=combined_ids)
    combined_tpm.insert(0, "Symbol", [f"SYN{index}" for index in range(N_GENES)])
    combined_tpm.index.name = "Gene ID"
    combined_tpm.to_csv(data_dir / "combined_expression.csv")

    clinical_samples = list(zip(legacy["sample_id"], legacy["Group"])) + list(
        zip(combined_ids, combined_groups)
    )
    write_clinical(data_dir / "Blood_Count_and_Drug_Info.xlsx", clinical_samples)
    print(f"Synthetic data written to {arguments.out}")
    print(f"  legacy development n={len(legacy)}; combined n={len(combined_ids)} "
          f"(held-out IDs {len(HELDOUT)}, ID601 excluded by the primary script)")


if __name__ == "__main__":
    main()
