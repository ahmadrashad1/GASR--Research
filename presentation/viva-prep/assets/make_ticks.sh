#!/usr/bin/env bash
# Generate assets/ticks.mp3: one low, short tick at each moment a number lands.
#
# Synthesised, not sampled, so there is no licence to clear and the file rebuilds
# identically from this script. Times are absolute film seconds: each scene's start
# (index.html) plus the local time its number's enter tween begins (compositions/).
# If a scene is retimed, retime its tick here too.
#
#   cd presentation/viva-prep && ./assets/make_ticks.sh
set -euo pipefail
cd "$(dirname "$0")/.."
TICKS_MS="1900 67600 82600 104000 129000 148400 182000 182700"
DUR=196
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

# one tick: 180 Hz sine, exponential decay, 0.25 s, at a quiet level (about -20 dBFS peak)
ffmpeg -nostdin -v error -y -f lavfi -i "aevalsrc=0.10*sin(2*PI*180*t)*exp(-t*28):d=0.25:s=48000" \
  "$TMP/tick.wav"

inputs=(); filt=""; n=0
for ms in $TICKS_MS; do
  inputs+=(-i "$TMP/tick.wav")
  filt+="[$n:a]adelay=${ms}|${ms}[t$n];"
  n=$((n+1))
done
mix=""; for i in $(seq 0 $((n-1))); do mix+="[t$i]"; done
filt+="${mix}amix=inputs=${n}:normalize=0,apad,atrim=0:${DUR}[out]"

ffmpeg -nostdin -v error -y "${inputs[@]}" -filter_complex "$filt" -map "[out]" \
  -t "$DUR" -ac 1 -ar 44100 -b:a 96k assets/ticks.mp3
echo "wrote assets/ticks.mp3: $n ticks, ${DUR} s"
