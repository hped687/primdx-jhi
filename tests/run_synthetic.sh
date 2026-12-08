#!/usr/bin/env bash
# End-to-end smoke test on synthetic data. Nothing is written inside the
# repository: data, feature sets and results all go to a temporary folder.
#
#   bash tests/run_synthetic.sh            # all four scripts
#   bash tests/run_synthetic.sh --quick    # skip the LASSO and sensitivity steps
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${PRIMDX_SYNTHETIC_DIR:-$(mktemp -d)}"
PYTHON="${PYTHON:-python}"

"$PYTHON" "$REPO/tests/make_synthetic_data.py" --out "$WORK"

export PRIMDX_BASE_DIR="$WORK/data"
export PRIMDX_FEATURE_SETS_FILE="$WORK/config/feature_sets.json"
export PRIMDX_OUTPUT_DIR="$WORK/results"
export MPLBACKEND=Agg

cd "$REPO/scripts"
if [[ "${1:-}" == "--quick" ]]; then
  "$PYTHON" -c "import primdx_locked_revalidation_with_lasso as m; m.RUN_EXPLORATORY_LASSO=False; m.main()"
else
  "$PYTHON" primdx_locked_revalidation_with_lasso.py
  "$PYTHON" primdx_sensitivity_analyses.py
fi
"$PYTHON" primdx_reviewer_analyses.py
"$PYTHON" primdx_publication_figures.py

echo
echo "Synthetic run complete. Outputs: $WORK/results"
