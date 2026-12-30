#!/usr/bin/env bash
# Nine runs, one at a time (the GPU is compute-bound; concurrency gains nothing).
# Seed-major order: one seed of every noise level completes before the next seed.
# Finished checkpoints are skipped, so the queue can be restarted safely.
set -uo pipefail
cd "$(dirname "$0")/../.."
for seed in 42 123 2026; do
  for sigma in 0.01 0 0.05; do
    name="nr_lstm_sigma${sigma}_seed${seed}"
    [ -f "model_ckpts/noise_reference/$name.pth" ] && continue
    echo "$(date -Is) start $name"
    TimeSeries/bin/python analysis/noise_reference/train.py --sigma "$sigma" --seed "$seed" \
      > "logs/$name.log" 2>&1
    echo "$(date -Is) exit $? $name"
  done
done
echo "$(date -Is) queue finished"
