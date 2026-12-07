# QPN-FSTC

Quantum Prototypical Networks for Few-Shot Text Classification.
Seven methods, one pipeline, byte-identical episodes, matched parameter budgets.

    prepare_data.py   once: FewRel -> frozen MiniLM cache -> FIXED episode sets
    qpn.py            all seven methods (--method), training and evaluation
    summarise.py      console table + CSV + booktabs LaTeX table
    figures.py        paper-ready vector PDF figures
    run_all.sh        full sweep: main grid + ablations

## Setup (run in Terminal, from this folder)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt

## 1. Prepare the data (once, a few minutes)

    python prepare_data.py --out data

Downloads FewRel 1.0, encodes 56,000 instances with a frozen `all-MiniLM-L6-v2`,
and writes the fixed evaluation episodes. **Do not run it twice** — every method
must score byte-identical episodes.

Splits are class-disjoint. FewRel's official test labels are not public, so:

| split | relations | source | used for |
|---|---|---|---|
| train | 52 | train_wiki | episodic training |
| val | 12 | train_wiki, held out | **all** model selection |
| test | 16 | val_wiki | scored once per method |

## 2. Quick check (~1 minute)

    mkdir -p /private/tmp/qpn_smoke
    python qpn.py --method variant_b --k_shot 1 --train_episodes 200 \
        --test_episodes 100 --val_episodes 50 --eval_every 100 \
        --results_dir /private/tmp/qpn_smoke --tag smoke_variant_b

## 3. Full sweep (a few hours — run it in a terminal you can leave open)

    bash run_all.sh

`run_all.sh` now delegates to `run_final.sh ablations`. It runs the main
baselines and the requested Variant B ablation grid. To inspect the grid and
write a status log without training, use `python run_ablations.py --dry-run`.

Then:

    python summarise.py --results_dir results
    python figures.py --results_dir results --out_dir paper/figures

## The methods

| `--method` | What it is |
|---|---|
| `nearest_centroid` | class means of the raw frozen embeddings, no training. Sanity floor |
| `classical_euclid` | Snell et al. ProtoNet, same linear projection, squared Euclidean |
| `classical_cosine` | as above, cosine similarity |
| `bypass` | circuit-bypass control (Liu et al.): PQC replaced by a classical layer of matched parameter count |
| `variant_a` | PQC → Pauli-Z expectation values → class means → Euclidean |
| `variant_b` | PQC → states → **density-matrix** prototype → fidelity |
| `variant_b_liu` | PQC → states → **amplitude-average** prototype (Liu et al. eq. 8) |

The whole contribution is one line of difference:

```
variant_b       F = (1/K) sum_i |<q|psi_i>|^2      sum of the squares   (incoherent)
variant_b_liu   F = |(1/K) sum_i <psi_i|q>|^2      square of the sum    (coherent)
```

## Resources at the default configuration

8 qubits, 96 gates (48 RY, 24 RZ, 24 CNOT), circuit depth 15, 256-amplitude state
vector. Trainable parameters: 3,072 classical / 3,120 Variant A / 3,121 Variant B /
3,136 bypass — matched to within 0.5%.

Roughly 65 ms per training episode. The simulation is overhead-bound, not
compute-bound, so a GPU barely helps; parallelise across seeds instead.

## Notes

- The encoder is frozen and cached; training never runs a transformer.
- `all-MiniLM-L6-v2` emits unit-norm vectors, so no dataset-level normalisation
  statistic is computed anywhere and nothing leaks across episodes.
- No BatchNorm or LayerNorm anywhere: batch statistics would mix support and query
  within an episode.
- Model selection uses validation **classes** only; test episodes are scored once.
- `--test_episodes` takes a prefix of the fixed set, so a short run evaluates on a
  strict subset of the same episodes a long run uses.

## Requested ablations

The Variant B grid varies 5-way 1-shot / 5-way 5-shot, 2/4/8/10 qubits,
`learned_linear` / `pca` / `lda` reduction, and seeds 0/1/2. It uses five
queries per class, three quantum layers, 5,000 training episodes, 300 fixed
validation episodes, and 1,000 fixed test episodes by default. Run it directly
with `python run_ablations.py`. Use `--jobs 3` to train three independent
configurations concurrently when the machine has enough memory. Its resumable status
and plain results table live in `results/ablation_log.csv`; detailed per-run
values remain in `results/*.json`.

The frozen MiniLM encoder produces 384 features. `learned_linear` trains the
bias-free 384-to-qubit-count projection jointly with the circuit. PCA uses
training embeddings only; LDA uses training embeddings and training relation
labels only. PCA/LDA are fitted once, saved in a reproducible local cache,
standardized by training-component mean and standard deviation, then frozen.
The result metadata records the sorted training relation-to-label mapping used
for LDA.
No validation or test examples are used to fit or scale them. This means the
reduction comparison also changes the number of trainable parameters. Qubit
count and circuit input width change together, so the qubit sweep measures
their combined effect.

The density-matrix prototype is evaluated through mean squared state overlaps,
which is exactly equal to constructing the full matrix for the present pure
states. `tests/test_density_equivalence.py` verifies the equality and gradients
with small explicit matrices; the full sweep uses the efficient overlap path.
