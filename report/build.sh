#!/usr/bin/env bash
# Build the FYP-2 final report to PDF, in the department's FAST-NUCES BS-FYP
# thesis template (fast-nuces-bs.cls).
#
# The report prints no number that the pipeline did not measure. make_tables.py --
# the same generator the LNCS manuscript uses -- reads results/*.json and writes
# generated_macros.tex and the tab_*.tex tables here, so the report, the paper and
# the result files cannot drift apart. If a figure is not in those files, it does
# not belong in this report.
#
#   ./build.sh
#
# Output: FYP2-FinalReport-S26-017-R-GASR.pdf, named for the submission form.
#
# The template also ships a Makefile driving latexmk + pdflatex. It works if a full
# TeX Live is installed, but it does not regenerate the macros, so a build through
# it can print stale numbers. Use this script.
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

# Plots are drawn by the manuscript's generator and shared rather than copied by
# hand, so a redraw cannot leave the report showing an older plot than the paper.
# figures/ is gitignored. ThesisFigs/ holds only the template's own FAST logo.
#
# qualitative.png is drawn over a real endoscopic frame and is never committed; if
# it has not been fetched, Chapter 4 says so in place of the figure.
mkdir -p figures
for f in analysis.pdf comparison.pdf timeline.pdf qualitative.png architecture.png \
         architecture_m5.png architecture_m6.png; do
  [ -f "../paper/lncs/figures/$f" ] && cp "../paper/lncs/figures/$f" figures/ || true
done

"$TECTONIC" -X compile thesis.tex --outdir . --keep-logs 2>&1 \
  | grep -vE '^note: (Running|Rerunning|Skipped)' || true

OUT="FYP2-FinalReport-S26-017-R-GASR.pdf"
cp thesis.pdf "$OUT"
echo
echo "  -> $PWD/$OUT  ($(pdfinfo "$OUT" | awk '/^Pages/{print $2}') pages, $(du -h "$OUT" | cut -f1))"
