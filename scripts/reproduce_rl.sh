#!/usr/bin/env bash
# Reconstructed from the experiment commands; run from any directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs
model=research_8x6patt_2stage.w
backup=model_1010k_backup.w
tc=model_v2_tc.w
tmp=research_next.w
workers="${THREADS:-8}"
seed="${SEED:-$(date +%s%N)}"
[[ -x ./2048 ]] || { echo "Run make first" >&2; exit 1; }
case "${1:-}" in
  init)
    [[ ! -e "$model" ]] || { echo "Model already exists; refusing to overwrite" >&2; exit 1; }
    [[ ! -e "$tmp" ]] || { echo "Temporary model exists; inspect it first" >&2; exit 1; }
    ./2048 -n '8x6patt@2=5000' -@ 0,16384 -t 10 -a 0.1 -p 1 -s "$seed" -o "$tmp" 2>&1 | tee "logs/init_$seed.log"
    [[ -s "$tmp" && $(stat -c%s "$tmp") -ge 1000000000 ]]
    mv -- "$tmp" "$model"
    ;;
  otd)
    [[ -s "$model" && ! -e "$tmp" ]]
    ./2048 -n 8x6patt@2 -@ 0,16384 -i "$model" -t 100 -a 0.1 -p "$workers" -s "$seed" -o "$tmp" 2>&1 | tee "logs/otd_$seed.log"
    [[ -s "$tmp" && $(stat -c%s "$tmp") -ge 1000000000 ]]
    mv -- "$tmp" "$model"
    ;;
  benchmark)
    [[ -s "$model" ]]
    for d in 1 2 3; do
      ./2048 -n 8x6patt@2 -@ 0,16384 -i "$model" -e 100x1 -d "${d}p" -c 256M -p 1 -s eval2028 -o "logs/benchmark_${d}p_$seed.x" 2>&1 | tee "logs/benchmark_${d}p_$seed.log"
    done
    ;;
  tc)
    [[ -s "$model" && ! -e "$tc" && ! -e model_v2_tc.partial.w ]]
    if [[ ! -e "$backup" ]]; then cp -- "$model" "$backup"; fi
    [[ -s "$backup" ]]
    ./2048 -n 8x6patt@2 -@ 0,16384 -i "$backup" -t 100 -a 1.0 -p "$workers" -s "$seed" -o model_v2_tc.partial.w 2>&1 | tee "logs/tc_$seed.log"
    [[ -s model_v2_tc.partial.w && $(stat -c%s model_v2_tc.partial.w) -ge 1000000000 ]]
    mv -- model_v2_tc.partial.w "$tc"
    ;;
  eval-tc)
    [[ -s "$tc" ]]
    ./2048 -n 8x6patt@2 -@ 0,16384 -i "$tc" -e 100x1 -d 3p -c 256M -p 1 -s eval2028 -o "logs/benchmark_v2_tc_$seed.x" 2>&1 | tee "logs/eval_v2_tc_$seed.log"
    ;;
  *) echo "Usage: bash scripts/reproduce_rl.sh {init|otd|benchmark|tc|eval-tc}" >&2; exit 2 ;;
esac
