#!/usr/bin/env bash
# Same model and training time in worlds with one ingredient removed; "full" is the matched control.
cd "$(dirname "$0")"
while pgrep -f 'train.py --minutes 40 --name prot[o]1' >/dev/null; do sleep 10; done
for w in full no_limit no_interactions same_competition; do
  [ -f "../../model_ckpts/community_icl/world_$w.done" ] && continue
  ../../TimeSeries/bin/python -u train.py --minutes 20 --name "world_$w" --world "$w" 2>&1 | grep --line-buffered -v Warn \
    | sed -u 's/np.float64(\([^)]*\))/\1/g' > "../../logs/icl_world_$w.log"
  if grep -q 'FINAL REAL' "../../logs/icl_world_$w.log"; then touch "../../model_ckpts/community_icl/world_$w.done"; fi
  echo "$w: $(tail -1 "../../logs/icl_world_$w.log")"
  nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader >/dev/null || { echo "GPU lost"; exit 1; }
done
