#!/bin/bash
# QPN-FSTC -- FINAL RESULTS. The headline table.
#
#   caffeinate -i bash run_final.sh              # main grid, ~1.5-2 h
#   caffeinate -i bash run_final.sh ablations    # main grid + ablations, +~40 min
#
# Resumable: a configuration whose results file already exists is skipped, so if
# the run is interrupted just start it again. Nothing is recomputed.
#
# Protocol follows Snell et al. (2017) as closely as the budget allows: training
# runs to a fixed episode count with the best-validation checkpoint retained
# (they train until validation loss stops improving), learning rate 1e-3 class,
# 1,000 test episodes, accuracy reported with 95% confidence intervals.
set -e

PY=${PY:-python}
TRAIN=${TRAIN:-5000}
TEST=${TEST:-1000}
VAL=${VAL:-300}
EVERY=${EVERY:-1000}
SEEDS=${SEEDS:-"0 1 2"}
mkdir -p results

run () {   # run <method> <k_shot> <seed> [width] -- width defaults to 8
  local m=$1 k=$2 s=$3 w=${4:-8}
  local tag="${m}_5way${k}shot_w${w}_seed${s}"
  if [ -f "results/${tag}.json" ]; then
    echo "  skip  ${tag}  (already done)"
    return
  fi
  echo "  run   ${tag}"
  $PY qpn.py --method "$m" --k_shot "$k" --seed "$s" --width "$w" --n_layers 3 \
      --train_episodes "$TRAIN" --test_episodes "$TEST" --val_episodes "$VAL" \
      --eval_every "$EVERY" --results_dir results
}

echo "=== MAIN GRID: 7 methods x {1,5}-shot x seeds [$SEEDS], $TRAIN train episodes ==="
for s in $SEEDS; do
  for k in 1 5; do
    # classical first -- these take seconds, so the table fills in early
    for m in nearest_centroid classical_euclid classical_cosine bypass; do
      run "$m" "$k" "$s"
    done
    # unconstrained classical reference: the same method at its natural width,
    # not handicapped to the qubit budget. Costs seconds, and it is the row that
    # answers "what does the whole quantum pipeline cost you?"
    for m in classical_euclid classical_cosine; do
      run "$m" "$k" "$s" 64
    done
    # then the quantum arms
    for m in variant_a variant_b variant_b_liu; do
      run "$m" "$k" "$s"
    done
  done
done

if [ "$1" = "matched" ] || [ "$2" = "matched" ]; then
  echo
  echo "=== MATCHED-BUDGET PAIR: 64 features, ~24.6k parameters, both arms ==="
  echo "    classical_euclid width 64        24,576 params, 64 features"
  echo "    variant_b 8 qubits x 8 layers    24,705 params, 64 features (per-layer encoding)"
  for s in $SEEDS; do
    for k in 1 5; do
      for m in variant_b variant_b_liu; do
        tag="${m}_5way${k}shot_w8L8pl_seed${s}"
        [ -f "results/${tag}.json" ] && { echo "  skip  $tag"; continue; }
        echo "  run   $tag"
        $PY qpn.py --method "$m" --k_shot "$k" --seed "$s" --width 8 --n_layers 8 \
            --per_layer_features --train_episodes "$TRAIN" --test_episodes "$TEST" \
            --val_episodes "$VAL" --eval_every "$EVERY" --results_dir results
      done
    done
  done
fi

if [ "$1" = "ablations" ] || [ "$2" = "ablations" ]; then
  echo
  echo "=== ABLATIONS (variant_b, 1-shot, seed 0) ==="
  for w in 4 6 10; do
    tag="variant_b_5way1shot_w${w}_seed0"
    [ -f "results/${tag}.json" ] && { echo "  skip  $tag"; continue; }
    $PY qpn.py --method variant_b --k_shot 1 --seed 0 --width "$w" --n_layers 3 \
        --train_episodes "$TRAIN" --test_episodes "$TEST" --val_episodes "$VAL" \
        --eval_every "$EVERY" --results_dir results
  done
  for L in 1 2 5; do
    tag="variant_b_layers${L}_seed0"
    [ -f "results/${tag}.json" ] && { echo "  skip  $tag"; continue; }
    $PY qpn.py --method variant_b --k_shot 1 --seed 0 --width 8 --n_layers "$L" \
        --train_episodes "$TRAIN" --test_episodes "$TEST" --val_episodes "$VAL" \
        --eval_every "$EVERY" --results_dir results --tag "$tag"
  done
  for opt in no_entangle no_reupload; do
    tag="variant_b_${opt}_seed0"
    [ -f "results/${tag}.json" ] && { echo "  skip  $tag"; continue; }
    $PY qpn.py --method variant_b --k_shot 1 --seed 0 --width 8 --n_layers 3 \
        --"$opt" --train_episodes "$TRAIN" --test_episodes "$TEST" \
        --val_episodes "$VAL" --eval_every "$EVERY" --results_dir results --tag "$tag"
  done
fi

echo
echo "=== RESULTS ==="
$PY summarise.py --results_dir results
$PY figures.py --results_dir results --out_dir paper/figures || true
echo
echo "Table also written to paper/main_table.tex (booktabs, ready to paste)."
