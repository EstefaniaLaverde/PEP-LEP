#!/usr/bin/env bash
# Chapter 5 experiments, in the order they should be run.
# Run from anywhere; every script resolves its own paths.
#
#   SAGE_PY   the Python interpreter that has SageMath. Default: "sage -python".
#             Examples: SAGE_PY="sage -python" ./run_all.sh smoke
#                       SAGE_PY=~/sagevenv/bin/python ./run_all.sh smoke   (passagemath install)
#   JOBS      number of cores used: the long steps are split into JOBS parallel shards
#             (default 5, i.e. 5 cores). Each shard is a separate single-threaded process
#             writing its own CSV; the analysis scripts read all of them.
#
# Usage:
#   ./run_all.sh smoke      # ~10 minutes: every experiment on tiny grids, to check that all runs
#   ./run_all.sh measure    # 5.2.3 + 5.3/5.4/5.5 measurements (no decoding)
#   ./run_all.sh repair     # 5.6 (long; see the upper bound printed at start)
#   ./run_all.sh less       # 5.7 (long; set LESS_CHANNELS in run_repair_comparison.py after 5.5)
#   ./run_all.sh selectors  # 5.9 selector comparison (coverage and region size, no decoding), then its plots
#   ./run_all.sh analyze    # every figure and table (plain python3 with pandas + matplotlib is enough)
#   ./run_all.sh status     # how many rows each results CSV has
set -euo pipefail
cd "$(dirname "$0")"
SAGE_PY=${SAGE_PY:-"sage -python"}
JOBS=${JOBS:-5}
# One core per shard: stop numpy/scipy/BLAS inside each process from spawning extra threads,
# so that JOBS shards use exactly JOBS cores.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=${PY:-python3}

sharded() {   # sharded <script> <args...>: runs JOBS shards in parallel and waits for all of them
  echo "running $1 on $JOBS cores ($JOBS shards); logs in experiments/logs/"
  local pids=()
  for ((i = 0; i < JOBS; i++)); do
    $SAGE_PY "$@" --shard "$i/$JOBS" > "logs/$(basename "$1" .py)_$(echo "$*" | tr -c 'a-zA-Z0-9' '_' | tail -c 40)_shard$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
}
mkdir -p logs

case "${1:-}" in
  smoke)
    $SAGE_PY 5_1_setup/make_setup_table.py
    $SAGE_PY 5_2_approximation_quality/run_z_channel_sweep.py --smoke
    $SAGE_PY instance_statistics/run_instance_statistics.py --preset smoke
    $SAGE_PY 5_6_measured_repair/run_repair_comparison.py --preset smoke
    $SAGE_PY 5_9_selector_comparison/run_selector_comparison.py --preset smoke
    echo "smoke OK. Inspect 5_2_approximation_quality/results/z_channel_smoke.csv,"
    echo "instance_statistics/results/smoke_*.csv and 5_6_measured_repair/results/repair_smoke.csv,"
    echo "then delete them (they are not used by the analysis)."
    ;;
  measure)
    $SAGE_PY 5_1_setup/make_setup_table.py
    sharded 5_2_approximation_quality/run_z_channel_sweep.py
    sharded instance_statistics/run_instance_statistics.py --preset main
    sharded instance_statistics/run_instance_statistics.py --preset less_weights
    ;;
  repair)
    sharded 5_6_measured_repair/run_repair_comparison.py --preset 5.6
    ;;
  less)
    sharded 5_6_measured_repair/run_repair_comparison.py --preset 5.7
    ;;
  selectors)
    t0=$(date +%s)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 5.9 selector comparison started (progress: tail -f logs/run_selector_comparison_*.log)"
    sharded 5_9_selector_comparison/run_selector_comparison.py --preset main
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] measurement done in $(( ($(date +%s) - t0) / 60 )) min; making the plots"
    $PY 5_9_selector_comparison/analyze_selector_comparison.py --preset main
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 5.9 DONE. Figures in 5_9_selector_comparison/figures/"
    if command -v osascript >/dev/null 2>&1; then
      osascript -e 'display notification "Selector comparison finished; plots ready" with title "PEP-LEP experiments"' || true
    fi
    ;;
  analyze)
    $PY 5_2_approximation_quality/plot_z_channel.py
    $PY 5_3_rmax_prediction/analyze_rmax.py --preset main
    $PY 5_4_asymptotic_comparison/cost_model.py
    $PY 5_5_less_cost_estimate/less_cost_estimate.py --p-pair-from-5-7
    $PY 5_6_measured_repair/analyze_repair.py || echo "(5.6 not run yet)"
    $PY 5_7_less_recoveries/analyze_less_recoveries.py || echo "(5.7 not run yet)"
    $PY 5_9_selector_comparison/analyze_selector_comparison.py --preset main || echo "(5.9 not run yet)"
    ;;
  status)
    find . -path '*/results/*.csv' -exec sh -c 'printf "%8d  %s\n" $(($(wc -l < "$1") - 1)) "$1"' _ {} \; | sort -k2
    ;;
  *)
    sed -n '2,19p' "$0"
    exit 1
    ;;
esac
