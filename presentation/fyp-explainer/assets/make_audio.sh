#!/usr/bin/env bash
# Builds the film's two non-voice tracks, deterministically, from one
# retrieved music cue. Run from the project root:
#
#     bash assets/make_audio.sh
#
# Outputs assets/bed.mp3 and assets/ticks.mp3, both exactly FILM seconds
# long so each mounts as a single <audio> at data-start="0".
#
# bed.mp3 has two layers.
#
# The CUE is placed three times rather than looped: the catalogue returned a
# 37 s piece with 4.8 s of silence at its head and a swell at 36.5 s. Looped
# nineteen times under a twelve-minute narration that swell would recur every
# 37 seconds. So it is used where it earns its place -- under the opening
# question, as the riser into the ranking, and under the close.
#
# The PAD runs underneath for the whole film, and it is not decoration. With
# the cue alone, the first render went to absolute digital silence (-91 dBFS)
# at 19 of the 21 scene cuts, 2.1 to 2.7 s each, 41.5 s in all: wherever the
# narration drew breath on a cut and no cue was playing, the track was simply
# dead. In a room that reads as the file having stopped. The pad is the same
# retrieved piece reduced to its harmonic body -- a steady 8 s region, low-
# passed to 400 Hz so no melody survives, looped by repeated crossfade and
# set about 17 dB under the voice. It is heard as the room, not as music.
set -euo pipefail

FILM=709.19
SRC=assets/bgm/track.mp3
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

[ -f "$SRC" ] || { echo "missing $SRC -- re-run media-use bgm retrieve" >&2; exit 1; }

# ---------------------------------------------------------------------------
# The cue, trimmed past its silent head, normalised off the 0 dBTP ceiling
# the retrieved file sits on, and set to -31 LUFS: under a voice, not beside
# it.
# ---------------------------------------------------------------------------
ffmpeg -nostdin -v error -y -i "$SRC" \
  -af "atrim=4.4:36.9,asetpts=N/SR/TB,afade=t=in:st=0:d=1.6,afade=t=out:st=30.0:d=2.5,loudnorm=I=-31:TP=-1.5:LRA=11" \
  -ar 44100 -ac 1 "$TMP/cue.wav"

# ---------------------------------------------------------------------------
# The pad. An 8 s cell from the cue's steadiest region -- the piece dips to
# -46 dB at 16-20 s, so 20-28 s is used -- stripped to 400 Hz and below, then
# doubled seven times by 3 s crossfade (8 -> 13 -> 23 -> 43 -> 83 -> 163 ->
# 323 -> 643 -> 1283 s) and cut to length. Crossfading rather than butt-
# joining is what keeps the loop from ticking once a cycle.
# ---------------------------------------------------------------------------
ffmpeg -nostdin -v error -y -i "$TMP/cue.wav" \
  -af "atrim=20.0:28.0,asetpts=N/SR/TB,lowpass=f=400,volume=7dB" \
  -ar 44100 -ac 1 "$TMP/pad0.wav"

for i in 0 1 2 3 4 5 6 7; do
  ffmpeg -nostdin -v error -y -i "$TMP/pad${i}.wav" -i "$TMP/pad${i}.wav" \
    -filter_complex "[0:a][1:a]acrossfade=d=3:c1=tri:c2=tri[out]" \
    -map "[out]" -ar 44100 -ac 1 "$TMP/pad$((i + 1)).wav"
done

# Three cue placements, in film seconds:
#   2.0   under the opening question (s01)
#   424.0 the riser into the ranking (s15 opens at 428.82)
#   686.0 under the close (s21 opens at 686.36)
#
# The pad is faded in over the first 2 s and out over the last 2 s, so the
# film still opens and closes on true silence rather than on a cut to room
# tone -- the only two places in the film where silence is the intention.
ffmpeg -nostdin -v error -y \
  -i "$TMP/cue.wav" -i "$TMP/cue.wav" -i "$TMP/cue.wav" -i "$TMP/pad8.wav" \
  -filter_complex "\
    [0:a]adelay=2000|2000[a0]; \
    [1:a]adelay=424000|424000[a1]; \
    [2:a]adelay=686000|686000[a2]; \
    [3:a]atrim=0:${FILM},asetpts=N/SR/TB,\
         afade=t=in:st=0:d=2.0,afade=t=out:st=$(echo "$FILM - 2.0" | bc -l):d=2.0[a3]; \
    [a0][a1][a2][a3]amix=inputs=4:normalize=0:dropout_transition=0[m]; \
    [m]apad[out]" \
  -map "[out]" -t "$FILM" -ar 44100 -ac 1 -b:a 128k assets/bed.mp3

# ---------------------------------------------------------------------------
# One low tick as each measured number lands. Times are film seconds, read
# off the scene starts in index.html plus the beat offset inside each scene;
# retime a number there and here together.
# ---------------------------------------------------------------------------
TICKS="
32.22   # s02  10 recordings
59.00   # s02  the recording's own future
116.03  # s05  26.37 dB
176.00  # s07  5,233 windows
187.81  # s08  16,318,467 parameters
211.31  # s08  0.00746 lands on the axis
313.33  # s11  8th -> 1st
376.16  # s12  6 / 6
417.18  # s14  r = 0.76
453.22  # s15  +20.6 %
455.42  # s15  +9.1 %
457.62  # s15  +7.3 %
499.10  # s16  10 / 10
527.34  # s17  5x faster
586.56  # s19  +0.65 dB
"

ffmpeg -nostdin -v error -y -f lavfi \
  -i "aevalsrc=0.085*sin(2*PI*174*t)*exp(-t*26):d=0.25:s=48000" "$TMP/tick.wav"

inputs=(); filt=""; n=0
while read -r line; do
  t=$(echo "$line" | sed 's/#.*//' | tr -d '[:space:]')
  [ -z "$t" ] && continue
  ms=$(printf '%.0f' "$(echo "$t * 1000" | bc -l)")
  inputs+=(-i "$TMP/tick.wav")
  filt+="[${n}:a]adelay=${ms}|${ms}[t${n}]; "
  n=$((n + 1))
done <<< "$TICKS"

mix=""; for i in $(seq 0 $((n - 1))); do mix+="[t${i}]"; done
filt+="${mix}amix=inputs=${n}:normalize=0[m]; [m]apad[out]"

# -t is required: apad produces an infinite stream and atrim alone will not
# stop ffmpeg writing.
ffmpeg -nostdin -v error -y "${inputs[@]}" -filter_complex "$filt" \
  -map "[out]" -t "$FILM" -ar 44100 -ac 1 -b:a 96k assets/ticks.mp3

echo "wrote assets/bed.mp3 and assets/ticks.mp3 (${n} ticks, ${FILM}s)"
