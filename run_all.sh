#!/bin/bash
# QPN-FSTC midterm experiment sweep.
#   bash run_all.sh            (logs to results/run.log)
# Main grid: 7 methods x {1,5}-shot x 3 seeds, plus qubit and circuit ablations.
set -e
mkdir -p results
PY=${PY:-python}
TRAIN=${TRAIN:-3000}
TEST=${TEST:-1000}
VAL=${VAL:-300}

echo "=== main grid ==="
for seed in 0 1 2; do
  for k in 1 5; do
    for m in nearest_centroid classical_euclid classical_cosine bypass variant_a variant_b variant_b_liu; do
      echo "--- $m k=$k seed=$seed ---"
      $PY qpn.py --method $m --k_shot $k --seed $seed --width 8 --n_layers 3 \
        --train_episodes $TRAIN --test_episodes $TEST --val_episodes $VAL --eval_every 500
    done
  done
done

echo "=== ablation: qubit count (variant_b, 1-shot, seed 0) ==="
for w in 4 6 10; do
  $PY qpn.py --method variant_b --k_shot 1 --seed 0 --width $w --n_layers 3 \
    --train_episodes $TRAIN --test_episodes $TEST --val_episodes $VAL --eval_every 500
done

echo "=== ablation: circuit depth (variant_b, 1-shot, seed 0) ==="
for L in 1 2 5; do
  $PY qpn.py --method variant_b --k_shot 1 --seed 0 --width 8 --n_layers $L \
    --train_episodes $TRAIN --test_episodes $TEST --val_episodes $VAL --eval_every 500 \
    --tag variant_b_layers${L}_seed0
done

echo "=== ablation: entangling and re-uploading (variant_b, 1-shot, seed 0) ==="
$PY qpn.py --method variant_b --k_shot 1 --seed 0 --no_entangle \
  --train_episodes $TRAIN --test_episodes $TEST --val_episodes $VAL --eval_every 500 \
  --tag variant_b_noentangle_seed0
$PY qpn.py --method variant_b --k_shot 1 --seed 0 --no_reupload \
  --train_episodes $TRAIN --test_episodes $TEST --val_episodes $VAL --eval_every 500 \
  --tag variant_b_noreupload_seed0

echo "=== done ==="
$PY summarise.py --results_dir results
