#!/usr/bin/env bash
# Assemble the finalisation bundle from the repository.
#
# Everything in fyp-finalised/ is a copy: of a tracked source, of a build product,
# or of patient imagery. None of it is committed, for the reasons .gitignore gives
# in each case. This script is what puts it back, so a clone plus one command plus
# a Drive mount reproduces the whole handover folder.
#
#   ./fyp-finalised/assemble.sh
#
# It never fails on a missing input. It copies what is there, lists what is not,
# and says where each missing thing comes from — a bundle that is 90% built and
# honest about the rest is more useful than one that aborts on the first gap.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
OUT="$ROOT/fyp-finalised"

missing=()
copied=0

take() {                       # take <src> <dest-dir> [note-if-absent]
  local src="$1" dst="$2" note="${3:-}"
  if [ -e "$ROOT/$src" ]; then
    mkdir -p "$OUT/$dst"
    cp -R "$ROOT/$src" "$OUT/$dst/"
    copied=$((copied + 1))
  else
    missing+=("$src${note:+  — $note}")
  fi
}

echo "assembling $OUT"
rm -rf "$OUT"/[0-7]-*
mkdir -p "$OUT"

# 0 · the final report, which is what the department receives
take report/FYP2-FinalReport-S26-017-R-GASR.pdf  0-final-report  "run report/build.sh"
for f in thesis.tex fast-nuces-bs.cls tikz-uml.sty sections ThesisFigs Makefile \
         build.sh; do
  take "report/$f"                     0-final-report/source
done

# 1 · the paper, and the source it is built from
take paper/lncs/GASR_LNCS.pdf          1-paper            "run paper/lncs/build.sh"
for f in main.tex refs.bib make_tables.py make_figures.py make_pixels.py \
         build.sh fetch_figures.sh llncs.cls splncs04.bst README.md figures; do
  take "paper/lncs/$f"                 1-paper/source
done

# 2 · what is shown in the room
take presentation/FYP2_Final_Eval.pdf        2-presentation
take presentation/FYP2_Final_Eval_Backup.pdf 2-presentation
take presentation/FYP2_Final_Eval_Deck.html  2-presentation
take presentation/FYP2_Final_Eval_Deck.pptx  2-presentation
take presentation/FYP2_Mid_Eval_Deck.pdf     2-presentation
take presentation/build_final_surgical.py    2-presentation/source
take presentation/build_surgical.py          2-presentation/source
take presentation/surgical_theme.py          2-presentation/source
take presentation/arch_svg.py                2-presentation/source

# 3 · the demonstrator. Opens by double-click, no server, no network.
take demo/clinical/index.html          3-demonstrator
take demo/clinical/README.md           3-demonstrator
take demo/clinical/demo_data.js        3-demonstrator  "Module 9 regenerates it; or copy from Drive"
take demo/clinical/frames              3-demonstrator  "real endoscopic stills — copy from Drive, never from git"

# 4 · the viva film
mkdir -p "$OUT/4-viva-film"
if compgen -G "$ROOT/presentation/viva-prep/renders/*.mp4" >/dev/null; then
  cp "$(ls -t "$ROOT"/presentation/viva-prep/renders/*.mp4 | head -1)" "$OUT/4-viva-film/"
  copied=$((copied + 1))
else
  missing+=("presentation/viva-prep/renders/*.mp4  — cd presentation/viva-prep && npm run render")
fi
for f in STORYLINES.md SPEC.md REVIEW.md; do take "presentation/viva-prep/$f" 4-viva-film; done

# 5 · the evidence behind every number
take docs/TESTING.md                   5-evidence
take results                           5-evidence
take module5_quality_tests.py          5-evidence/source
take tests                             5-evidence/source
take tools                             5-evidence/source

# 6 · the project record
take README.md                         6-record
take ROADMAP.md                        6-record
take RUNBOOK.md                        6-record
take FYP1-FinalReport-S26-017-R-GASR.pdf 6-record

# 7 · the pipeline itself
for f in module4_improved.py module5_diffusion.py module5_eval_sweep.py \
         module6_prediction.py module7_baselines.py module8_hpo.py \
         module8_study_c.py module9_demo_export.py module9_demo_standalone.py \
         module10_reviewer_gaps.py gsplat_setup.py closeout_audit.py; do
  take "$f"                            7-code
done
take serve                             7-code
rm -rf "$OUT/7-code/serve/__pycache__" "$OUT/7-code/serve/live_bundle.npz" \
       "$OUT/7-code/serve/doctors.json" 2>/dev/null

find "$OUT" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null

echo
echo "  copied $copied items -> $(du -sh "$OUT" | cut -f1)"
if [ ${#missing[@]} -gt 0 ]; then
  echo
  echo "  NOT in the bundle (${#missing[@]}):"
  printf '    %s\n' "${missing[@]}"
fi
echo
echo "  start at $OUT/README.md"
