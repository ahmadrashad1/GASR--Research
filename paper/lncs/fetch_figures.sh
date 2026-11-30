#!/usr/bin/env bash
# Fetch the two figures that cannot be redrawn locally: both draw the predicted
# motion field over real endoscopic frames, so they need the frames, and for the
# same reason they are not committed (see ../../.gitignore).
#
# The three plot figures are NOT fetched -- make_figures.py redraws them from
# results/*.json at the size they are printed, because the pipeline's own PNGs are
# sized for a notebook and come out at about 2 pt type in an LNCS column.
#
#   ./fetch_figures.sh /path/to/EndoGaussian     # a local copy or a Drive mount
#   ./fetch_figures.sh gdrive:EndoGaussian       # straight from rclone
#
set -euo pipefail
cd "$(dirname "$0")"
SRC="${1:-${DRIVE_BASE:-}}"
[ -n "$SRC" ] || { echo "usage: ./fetch_figures.sh <EndoGaussian path or rclone remote>" >&2; exit 1; }
mkdir -p figures

get () {   # get <source-relative-path> <destination>
  if [[ "$SRC" == *:* ]]; then
    rclone copyto "$SRC/$1" "$2" && echo "  $2"
  elif [ -f "$SRC/$1" ]; then
    cp "$SRC/$1" "$2" && echo "  $2"
  else
    echo "  (missing: $SRC/$1)"
  fi
}

get module6/visuals/side_by_side_workspace_v2.png  figures/qualitative.png
get module6/visuals/denoising_workspace_v2.png     figures/denoising.png
echo "done -- rebuild with ./build.sh"
