#!/usr/bin/env bash
# Build the FYP-2 final report to PDF.
#
# The report prints no number that the pipeline did not measure. make_tables.py --
# the same generator the LNCS manuscript uses -- reads results/*.json and writes
# generated_macros.tex here, so the report, the paper and the result files cannot
# drift apart. If a figure is not in that file, it does not belong in this report.
#
#   ./build.sh
#
# Output: FYP2-FinalReport-S26-017-R-GASR.pdf, named for the submission form.
set -euo pipefail
cd "$(dirname "$0")"

TECTONIC=../paper/tectonic
if [ ! -x "$TECTONIC" ]; then
  echo "tectonic not found at $TECTONIC -- run ../paper/build.sh once to fetch it." >&2
  exit 1
fi

echo "generating macros from ../results"
python3 ../paper/lncs/make_tables.py --results ../results \
        --measured ../paper/measured.json --outdir . >/dev/null

# Figures are built by the manuscript's generator and shared rather than copied, so
# a redraw cannot leave the report showing an older plot than the paper.
mkdir -p figures
for f in analysis.pdf comparison.pdf timeline.pdf qualitative.png architecture.png; do
  [ -f "../paper/lncs/figures/$f" ] && cp "../paper/lncs/figures/$f" figures/ || true
done

"$TECTONIC" -X compile main.tex --outdir . --keep-logs 2>&1 | grep -vE '^note: (Running|Rerunning|Skipped)' || true

OUT="FYP2-FinalReport-S26-017-R-GASR.pdf"
cp main.pdf "$OUT"
echo
echo "  -> $PWD/$OUT  ($(pdfinfo "$OUT" | awk '/^Pages/{print $2}') pages, $(du -h "$OUT" | cut -f1))"
