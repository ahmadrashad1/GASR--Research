#!/usr/bin/env bash
# Build the LNCS manuscript to PDF.
#
# Tables and macros are regenerated from results/ first, so the PDF can never
# disagree with the result files. Uses the tectonic binary already fetched for the
# IEEE build in the parent directory; if it is not there, build.sh there fetches it.
#
#   ./build.sh
#
set -euo pipefail
cd "$(dirname "$0")"

TECTONIC=../tectonic
if [ ! -x "$TECTONIC" ]; then
  echo "tectonic not found at $TECTONIC -- run ../build.sh once to fetch it." >&2
  exit 1
fi

echo "generating tables from ../../results"
python3 make_tables.py --outdir .

# The plot figures are redrawn from the same result files, at the size they are
# printed. They are committed as PDF, so a machine without matplotlib still builds
# the paper -- it just will not pick up a change to results/.
if python3 -c "import matplotlib" 2>/dev/null; then
  echo "redrawing figures from ../../results"
  python3 make_figures.py --outdir figures
else
  echo "matplotlib not installed -- keeping the committed figures/*.pdf"
fi

# Two passes plus BibTeX. tectonic runs the whole cycle itself, including biber or
# bibtex as the document requires, so one invocation is enough.
"$TECTONIC" -X compile main.tex --outdir .

cp main.pdf GASR_LNCS.pdf
echo "-> $(pwd)/GASR_LNCS.pdf"
