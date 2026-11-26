#!/usr/bin/env bash
# Times the reference and optimised routines on a set of configurations,
# once with one thread and once with every core, and writes a CSV.
# Usage: scripts/benchmark.sh [output.csv] [repeats]
set -euo pipefail

out="${1:-results/benchmark.csv}"
repeats="${2:-3}"
cores="$(nproc)"
configs=(
  "16 16 7 32 32"
  "64 64 7 32 32"
  "16 32 7 64 128"
  "64 64 3 128 128"
  "128 128 3 128 32"
)

median() { sort -n | awk '{a[NR]=$1} END {print (NR%2) ? a[(NR+1)/2] : int((a[NR/2]+a[NR/2+1])/2)}'; }

echo "width,height,kernel_order,channels,kernels,threads,reference_us,optimised_us,speedup_x" > "$out"
for config in "${configs[@]}"; do
  for threads in 1 "$cores"; do
    refs=(); opts=()
    for _ in $(seq "$repeats"); do
      run="$(OMP_NUM_THREADS="$threads" ./conv-harness $config)"
      grep -q 'within acceptable range' <<< "$run" || { echo "Output mismatch for: $config" >&2; exit 1; }
      refs+=("$(sed -n "s/^David's conv time: \([0-9]*\).*/\1/p" <<< "$run")")
      opts+=("$(sed -n 's/^Student conv time: \([0-9]*\).*/\1/p' <<< "$run")")
    done
    ref="$(printf '%s\n' "${refs[@]}" | median)"
    opt="$(printf '%s\n' "${opts[@]}" | median)"
    speedup="$(awk -v r="$ref" -v o="$opt" 'BEGIN {printf "%.2f", r/o}')"
    echo "${config// /,},$threads,$ref,$opt,$speedup" | tee -a "$out"
  done
done
echo "Wrote $out (${cores} cores available)."
