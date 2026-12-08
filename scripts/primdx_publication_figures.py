# -*- coding: utf-8 -*-
"""
PrimDx publication figures for JHI (final submission)
=====================================================

Builds Figures 2, 3, S1 and S2 to the Journal of Human Immunity figure
requirements from the files already written by the analysis scripts. It never
refits or re-thresholds PrimDx and does not change any reported number.

Run AFTER:
    python primdx_locked_revalidation_with_lasso.py
    python primdx_sensitivity_analyses.py            (needed for Figure S2 only)

Then:
    python primdx_publication_figures.py

Inputs (all read from OUTPUT_DIR, the same folder the analysis scripts use)
    development_nested_oof_predictions.csv                  Figures 2A, S1A
    heldout_predictions.csv                                 Figures 2A, 2B, S1B
    sensitivity_analyses/smote_vs_no_smote_sample_predictions.csv   Figure S2
    Figure 3 uses the values in Table 3 (FIGURE3_VALUES below), so the figure
    and the table cannot disagree. To plot a different set of values, save a
    CSV with the same columns and pass --figure3-csv path/to/file.csv

Output: OUTPUT_DIR/publication_figures/
    FigureN.eps   vector, editable in Illustrator; text kept as text (preferred)
    FigureN.pdf   vector, same content
    FigureN.tif   600 dpi, LZW-compressed RGB
    figure_check_report.csv   size, resolution and font checks for every file

JHI requirements applied
    * Arial throughout; 8 pt for most text, 10 pt bold panel letters, nothing
      below 6 pt (JHI minimum is 5 pt).
    * Maximum 7 in wide x 9 in high; panels sized consistently within a figure.
    * 600 dpi raster output; vector EPS/PDF with fonts embedded as TrueType
      (Type 42), so text is not converted to outlines.
    * No titles or legends inside the image: figure legends are in the
      manuscript text. Panel letters only.
    * No transparency (EPS cannot store it) and no colour-only encoding of
      information that is not also given in the legend or axes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

try:
    from primdx_locked_revalidation_with_lasso import LOCKED_THRESHOLD, OUTPUT_DIR
except ImportError:  # pragma: no cover - lets the script run from another folder
    import os

    OUTPUT_DIR = Path(os.environ.get("PRIMDX_OUTPUT_DIR", "."))
    LOCKED_THRESHOLD = 0.60
    print(
        "[FIGURES] primdx_locked_revalidation_with_lasso.py not importable; "
        f"using OUTPUT_DIR={OUTPUT_DIR} and threshold {LOCKED_THRESHOLD}."
    )


# %% Configuration
FIGURE_DIR = OUTPUT_DIR / "publication_figures"
SENSITIVITY_DIR = OUTPUT_DIR / "sensitivity_analyses"

DPI = 600
MAX_WIDTH_IN = 7.0
MAX_HEIGHT_IN = 9.0
FONT_FAMILY = "Arial"
BASE_PT = 8
PANEL_LETTER_PT = 10
MIN_PT = 6

# Colours shared with Figure 1 (development = blue, held-out = orange).
DEVELOPMENT_COLOUR = "#2F5597"
HELDOUT_COLOUR = "#C55A11"
SIGNIFICANT_COLOUR = "#1B7F79"   # teal: FDR q < 0.05 (Figure 3 legend)
NONSIGNIFICANT_COLOUR = "#9A9A9A"
GREY = "#595959"

# Clinical-group codes written by the analysis scripts, and how they are
# labelled in Figure 2B. Every held-out participant with PI also has NCFB,
# so the PI group is labelled "PI with NCFB" there.
HELDOUT_GROUP_ORDER = ["PID", "Bronch", "Healthy"]
HELDOUT_GROUP_LABELS = {
    "PID": "PI with NCFB",
    "Bronch": "Non-PI NCFB",
    "Healthy": "Healthy",
}
HELDOUT_GROUP_COLOURS = {
    "PID": HELDOUT_COLOUR,
    "Bronch": "#7F7F7F",
    "Healthy": "#BFBFBF",
}

# Table 3 of the manuscript. Edit here, or pass --figure3-csv, if Table 3 changes.
FIGURE3_VALUES = pd.DataFrame(
    [
        ("Naïve B cells (%)", 30, 0.734, 0.517, 0.866, 0.0005),
        ("Memory B cells (%)", 24, -0.676, -0.848, -0.385, 0.0005),
        ("Switched-memory B cells (absolute)", 29, -0.661, -0.807, -0.362, 0.0005),
        ("Total B cells (absolute)", 36, -0.356, -0.622, -0.028, 0.037),
        ("NK cells (absolute)", 43, -0.591, -0.763, -0.350, 0.0005),
        ("CD4 T cells (absolute)", 43, -0.233, -0.518, 0.095, 0.134),
        ("IgM", 16, -0.757, -0.886, -0.436, 0.001),
        ("IgG", 17, -0.663, -0.836, -0.333, 0.006),
        ("IgA", 16, -0.639, -0.832, -0.234, 0.010),
    ],
    columns=["measure", "n", "rho", "ci_low", "ci_high", "fdr_q"],
)
# fdr_q of 0.0005 stands for the "<0.001" entries in Table 3; only the
# q < 0.05 cut-off is used for plotting.


# %% Style
def configure_style() -> None:
    try:
        font_manager.findfont(FONT_FAMILY, fallback_to_default=False)
        family = [FONT_FAMILY]
    except ValueError:
        print(
            f"[FIGURES] WARNING: {FONT_FAMILY} is not installed on this computer. "
            "A metric-compatible substitute will be used, but the EPS/PDF files "
            "will name that font instead of Arial. Run this script on a computer "
            "with Arial (any Windows or macOS machine) for the files you submit."
        )
        family = [FONT_FAMILY, "Liberation Sans", "Helvetica", "DejaVu Sans"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": family,
            "font.size": BASE_PT,
            "axes.titlesize": BASE_PT,
            "axes.labelsize": BASE_PT,
            "xtick.labelsize": BASE_PT,
            "ytick.labelsize": BASE_PT,
            "legend.fontsize": BASE_PT,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "lines.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,   # TrueType: text stays editable, not outlined
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": DPI,
            "figure.dpi": 100,
            "mathtext.default": "regular",
        }
    )


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.20, y: float = 1.04) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes, fontsize=PANEL_LETTER_PT,
        fontweight="bold", va="bottom", ha="left",
    )


def save_figure(fig: plt.Figure, name: str, report: list[dict]) -> None:
    width, height = fig.get_size_inches()
    if width > MAX_WIDTH_IN + 1e-6 or height > MAX_HEIGHT_IN + 1e-6:
        raise ValueError(f"{name} is {width:.2f} x {height:.2f} in; JHI maximum is 7 x 9 in.")

    smallest = min(
        (text.get_fontsize() for text in fig.findobj(matplotlib.text.Text) if text.get_text().strip()),
        default=BASE_PT,
    )
    if smallest < MIN_PT:
        raise ValueError(f"{name} contains {smallest:g} pt text; minimum used here is {MIN_PT} pt.")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{name}.eps", format="eps")
    fig.savefig(FIGURE_DIR / f"{name}.pdf", format="pdf")
    png = FIGURE_DIR / f"{name}_600dpi.png"
    fig.savefig(png, format="png", dpi=DPI, facecolor="white")
    plt.close(fig)

    image = Image.open(png).convert("RGB")
    image.save(FIGURE_DIR / f"{name}.tif", dpi=(DPI, DPI), compression="tiff_lzw")
    png.unlink()

    fonts_used = sorted(
        {font_manager.FontProperties(family=plt.rcParams["font.sans-serif"]).get_name()}
    )
    report.append(
        {
            "figure": name,
            "width_in": round(width, 2),
            "height_in": round(height, 2),
            "tiff_pixels": f"{image.width} x {image.height}",
            "tiff_dpi": DPI,
            "smallest_text_pt": smallest,
            "font": ";".join(fonts_used),
            "within_jhi_limits": True,
        }
    )
    print(f"[FIGURES] {name}: {width:.2f} x {height:.2f} in, {image.width} x {image.height} px.")


# %% Data
def read_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = {
        "development": OUTPUT_DIR / "development_nested_oof_predictions.csv",
        "heldout": OUTPUT_DIR / "heldout_predictions.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Run primdx_locked_revalidation_with_lasso.py first. Missing: " + "; ".join(missing)
        )
    development = pd.read_csv(paths["development"])
    heldout = pd.read_csv(paths["heldout"])
    for name, frame in [("development", development), ("held-out", heldout)]:
        for column in ["true_label", "ensemble_probability", "clinical_group"]:
            if column not in frame.columns:
                raise KeyError(f"{name} predictions lack column {column!r}.")
    return development, heldout


# %% Figure 2
def figure_2(development: pd.DataFrame, heldout: pd.DataFrame, report: list[dict]) -> None:
    fig, (ax_roc, ax_strip) = plt.subplots(
        1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.30}
    )

    # (A) ROC curves
    for label, frame, colour, style in [
        ("Development (OOF)", development, DEVELOPMENT_COLOUR, "-"),
        ("Held-out", heldout, HELDOUT_COLOUR, "-"),
    ]:
        y = frame["true_label"].to_numpy(dtype=int)
        p = frame["ensemble_probability"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax_roc.plot(
            fpr, tpr, color=colour, linestyle=style, linewidth=1.4,
            drawstyle="steps-post", label=f"{label}, AUC = {auc:.3f}",
        )
    ax_roc.plot([0, 1], [0, 1], color=GREY, linestyle=(0, (3, 2)), linewidth=0.7)
    ax_roc.set_xlim(-0.01, 1.0)
    ax_roc.set_ylim(0.0, 1.01)
    ax_roc.set_aspect("equal")
    ax_roc.xaxis.set_major_locator(MultipleLocator(0.2))
    ax_roc.yaxis.set_major_locator(MultipleLocator(0.2))
    ax_roc.set_xlabel("1 − specificity")
    ax_roc.set_ylabel("Sensitivity")
    ax_roc.legend(loc="lower right", handlelength=1.4, borderaxespad=0.1, handletextpad=0.4)
    panel_letter(ax_roc, "A")

    # (B) Held-out probabilities by clinical group
    groups = [group for group in HELDOUT_GROUP_ORDER if (heldout["clinical_group"] == group).any()]
    unknown = sorted(set(heldout["clinical_group"].astype(str)) - set(HELDOUT_GROUP_ORDER))
    if unknown:
        raise ValueError(f"Unexpected held-out clinical groups {unknown}; update HELDOUT_GROUP_LABELS.")
    rng = np.random.default_rng(20251218)  # fixed, so the jitter is reproducible
    for position, group in enumerate(groups):
        values = heldout.loc[heldout["clinical_group"] == group, "ensemble_probability"].to_numpy(float)
        jitter = rng.uniform(-0.16, 0.16, size=len(values))
        ax_strip.scatter(
            position + jitter, values, s=18, color=HELDOUT_GROUP_COLOURS[group],
            edgecolor="black", linewidth=0.4, zorder=3,
        )
        ax_strip.hlines(np.median(values), position - 0.28, position + 0.28,
                        color="black", linewidth=1.4, zorder=4)
    ax_strip.axhline(LOCKED_THRESHOLD, color=GREY, linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
    ax_strip.set_xticks(range(len(groups)))
    ax_strip.set_xticklabels(
        [
            f"{HELDOUT_GROUP_LABELS[group]}\n(n = {int((heldout['clinical_group'] == group).sum())})"
            for group in groups
        ]
    )
    ax_strip.set_xlim(-0.6, len(groups) - 0.4)
    ax_strip.set_ylim(0.0, 1.0)
    ax_strip.yaxis.set_major_locator(MultipleLocator(0.2))
    ax_strip.set_ylabel("PrimDx probability")
    ax_strip.tick_params(axis="x", length=0)
    # Make panel B the same plotting height as the square ROC panel.
    ax_strip.set_box_aspect(1)
    panel_letter(ax_strip, "B")

    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.17, top=0.92)
    save_figure(fig, "Figure2", report)


# %% Figure 3
def figure_3(values: pd.DataFrame, report: list[dict]) -> None:
    values = values.reset_index(drop=True)
    rows = len(values)
    fig, ax = plt.subplots(figsize=(5.0, 0.26 * rows + 0.75))
    positions = np.arange(rows)[::-1]
    significant = values["fdr_q"].to_numpy(float) < 0.05
    colours = np.where(significant, SIGNIFICANT_COLOUR, NONSIGNIFICANT_COLOUR)

    for y, (_, row), colour in zip(positions, values.iterrows(), colours):
        ax.hlines(y, row["ci_low"], row["ci_high"], color=colour, linewidth=1.3, zorder=2)
        ax.plot(row["rho"], y, marker="o", markersize=4.2, color=colour,
                markeredgecolor="black", markeredgewidth=0.4, zorder=3)
    ax.axvline(0, color=GREY, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    ax.set_yticks(positions)
    ax.set_yticklabels([f"{m} (n = {int(n)})" for m, n in zip(values["measure"], values["n"])])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-0.6, rows - 0.4)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlabel("Spearman ρ with PrimDx probability (95% CI)")
    fig.tight_layout(pad=0.3)
    save_figure(fig, "Figure3", report)


# %% Figure S1
def figure_s1(development: pd.DataFrame, heldout: pd.DataFrame, report: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.5), gridspec_kw={"wspace": 0.55})
    labels = ["Non-PI", "PI"]
    for ax, letter, heading, frame in [
        (axes[0], "A", "Development (out-of-fold)", development),
        (axes[1], "B", "Held-out", heldout),
    ]:
        y = frame["true_label"].to_numpy(dtype=int)
        prediction = (frame["ensemble_probability"].to_numpy(float) >= LOCKED_THRESHOLD).astype(int)
        matrix = confusion_matrix(y, prediction, labels=[0, 1])
        row_share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1.25)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{matrix[i, j]}\n({100 * row_share[i, j]:.0f}%)",
                    ha="center", va="center", fontsize=BASE_PT,
                    color="white" if row_share[i, j] > 0.6 else "black",
                )
        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel(f"PrimDx classification (threshold {LOCKED_THRESHOLD:.2f})")
        ax.set_ylabel("Reference diagnosis")
        ax.set_title(f"{heading}, n = {len(y)}", fontsize=BASE_PT, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        panel_letter(ax, letter, x=-0.42, y=1.02)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.2, top=0.88)
    save_figure(fig, "FigureS1", report)


# %% Figure S2
def figure_s2(report: list[dict]) -> None:
    path = SENSITIVITY_DIR / "smote_vs_no_smote_sample_predictions.csv"
    if not path.exists():
        print(f"[FIGURES] Figure S2 skipped: run primdx_sensitivity_analyses.py first ({path}).")
        return
    data = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    for dataset, label, colour, marker in [
        ("development_nested_oof", "Development", DEVELOPMENT_COLOUR, "o"),
        ("heldout", "Held-out", HELDOUT_COLOUR, "s"),
    ]:
        subset = data.loc[data["dataset"] == dataset]
        ax.scatter(
            subset["smote_probability"], subset["no_smote_probability"], s=14,
            marker=marker, color=colour, edgecolor="black", linewidth=0.3,
            label=f"{label}, n = {len(subset)}", zorder=3,
        )
    ax.plot([0, 1], [0, 1], color=GREY, linewidth=0.7, zorder=1)
    ax.axvline(LOCKED_THRESHOLD, color=GREY, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
    ax.axhline(LOCKED_THRESHOLD, color=GREY, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.set_xlabel("PrimDx probability with SMOTE")
    ax.set_ylabel("PrimDx probability without SMOTE")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    save_figure(fig, "FigureS2", report)


# %% Main
def main() -> None:
    parser = argparse.ArgumentParser(description="Build JHI-compliant PrimDx figures.")
    parser.add_argument("--figure3-csv", type=Path, default=None,
                        help="CSV with columns measure,n,rho,ci_low,ci_high,fdr_q (default: Table 3 values).")
    arguments = parser.parse_args()

    configure_style()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    report: list[dict] = []

    development, heldout = read_predictions()
    print(
        f"[FIGURES] Development n={len(development)} (PI={int(development['true_label'].sum())}); "
        f"held-out n={len(heldout)} (PI={int(heldout['true_label'].sum())})."
    )
    figure_2(development, heldout, report)

    figure3 = pd.read_csv(arguments.figure3_csv) if arguments.figure3_csv else FIGURE3_VALUES
    figure3.to_csv(FIGURE_DIR / "Figure3_source_values.csv", index=False)
    figure_3(figure3, report)

    figure_s1(development, heldout, report)
    figure_s2(report)

    pd.DataFrame(report).to_csv(FIGURE_DIR / "figure_check_report.csv", index=False)
    print(f"[FIGURES] Done. Files in {FIGURE_DIR}")


if __name__ == "__main__":
    sys.exit(main())
