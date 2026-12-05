#!/usr/bin/env bash
# Full reproduction run (several hours on an 8-core laptop). Logs in results/logs/.
# Resumable: an experiment whose results/<name>/manifest.json exists is skipped,
# so re-running this script after an interruption continues where it stopped.
# Do not run anything heavy alongside it: E1 measures single-thread latency.
cd "$(dirname "$0")"
VP=.venv/Scripts/vectorproof; [ -x "$VP" ] || VP=vectorproof
PY=.venv/Scripts/python; [ -x "$PY" ] || PY=python
mkdir -p results/logs
for e in e0_groundtruth e1_tradeoff e2_hardness e3_scaling e4_adaptive e5_dynamic e6_novel e6b_dense_fixed e6c_faiss_variants; do
  if [ -f "results/$e/manifest.json" ]; then echo "=== $e already done, skipping"; continue; fi
  echo "=== $e $(date)"
  if ! $VP run $e > results/logs/$e.log 2>&1; then echo "FAILED $e (see results/logs/$e.log)"; fi
done
if [ ! -f results/bench_exact/fits.csv ]; then
  echo "=== bench_exact $(date)"; $PY benchmarks/bench_exact.py > results/logs/bench_exact.log 2>&1 || echo "FAILED bench_exact"
fi
echo "=== figures $(date)"; $VP figures > results/logs/figures.log 2>&1 || echo "FAILED figures"
echo "=== all done $(date)"
