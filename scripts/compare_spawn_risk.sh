#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo "Usage: bash scripts/compare_spawn_risk.sh ENGINE MODEL OUTPUT_DIR" >&2
  exit 2
fi

engine=$1
model=$2
output=$3
[[ -x "$engine" && -s "$model" ]]
mkdir -p "$output"

for depth in 2p 3p; do
  games=100
  if [[ "$depth" == 3p ]]; then games=60; fi
  for risk in 0 0.7; do
    "$engine" -n 4x6patt -i "$model" -e "1x$games" -p 1 \
      -d "$depth" -c 64M -s "mingyun-spawn-eval-$depth" \
      -x "spawn-risk=$risk" > "$output/spawn-${depth}-${risk}.log"
    tail -n 13 "$output/spawn-${depth}-${risk}.log"
  done
done

for panel in confirm late; do
  for policy in baseline risk late-risk; do
    if [[ "$panel" == confirm && "$policy" == late-risk ]]; then continue; fi
    risk=0
    tile=0
    case "$policy" in
      risk) risk=0.7 ;;
      late-risk) risk=0.7; tile=4096 ;;
    esac
    "$engine" -n 4x6patt -i "$model" -e 1x500 -p 1 -d 2p -c 64M \
      -s "mingyun-spawn-${panel}-2p" -x "spawn-risk=$risk" "spawn-risk-tile=$tile" \
      > "$output/${panel}-2p-${policy}.log"
    tail -n 13 "$output/${panel}-2p-${policy}.log"
  done
done
