#!/usr/bin/env bash
# GloVe-100 replication (configs/glove/, results/glove/). Resumable like run_full.sh.
# Needs data/glove-100-angular.hdf5 (http://ann-benchmarks.com/glove-100-angular.hdf5, 463 MB).
cd "$(dirname "$0")"
VP=.venv/Scripts/vectorproof; [ -x "$VP" ] || VP=vectorproof
mkdir -p results/logs/glove
while [ ! -f data/glove-100-angular.hdf5 ]; do sleep 30; done
for e in e0_groundtruth e6_novel e6c_faiss_variants e2_hardness e1_tradeoff e4_adaptive e6b_dense_fixed; do
  if [ -f "results/glove/$e/manifest.json" ]; then echo "=== $e already done, skipping"; continue; fi
  echo "=== $e $(date)"
  if ! $VP run $e --config configs/glove/$e.yaml > results/logs/glove/$e.log 2>&1; then echo "FAILED $e (see results/logs/glove/$e.log)"; fi
done
echo "=== all done $(date)"
