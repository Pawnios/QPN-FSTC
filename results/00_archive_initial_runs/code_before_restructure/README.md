# QPN-FSTC: quantum prototypical networks for few-shot text classification

FewRel 1.0, 5-way 1-/5-shot. Every sentence is encoded once by a frozen
`all-MiniLM-L6-v2` (384-d), reduced to 8 features (learned linear, PCA or LDA,
fitted on training rows only) and classified by one of 7 methods on the same
1,000 fixed test episodes.

## Files

| File | Job |
| --- | --- |
| `prepare_data.py` | one-time: FewRel -> embeddings + fixed val/test episodes in `data/` (never rerun) |
| `qpn.py` | all methods; trains and evaluates ONE run into one folder |
| `reducers.py` | train-only PCA / LDA (cached in `data/reducers/`) |
| `studies.py` | every study's grid and README text, in one place |
| `run_study.py` | the only driver: dated sessions, resumable, parallel, writes tables + figures |
| `summarise.py` | summary.csv, paired.csv, results table (md/csv/png), session RESULTS.md |
| `figures.py` | all figures (PDF + PNG), one function per figure |
| `overlaps.py` | query-support overlap distributions (fidelity-concentration check) |
| `finite_shot.py` | study 06: swap-test / Hadamard-test sampling noise on trained models |
| `nc_dim_sweep.py` | study 03: nearest centroid vs PCA dimension |
| `make_variant_embeddings.py` | study 08: re-encode text without entity tags / masked (Mac, needs internet) |
| `vqc_circuit_diagram.py` | circuit diagram (needs reportlab) |
| `tests/` | density-matrix / B-Liu formulas against the real code; reducers; run names |

## Methods (all at 8 features; quantum = 8 qubits, 3 layers, depth 15)

| `--method` | Score | Learned temperature tau starts at |
| --- | --- | --- |
| `nearest_centroid` | -squared distance to class mean, no training (PCA/LDA only) | none |
| `classical_euclid` | -tau x squared Euclidean distance to prototype | 1 |
| `classical_cosine` | tau x cosine similarity | 10 |
| `bypass` | pi*tanh angles -> classical n x n layer -> Euclidean | 1 |
| `variant_a` | circuit -> Pauli-Z expectations -> Euclidean | 1 |
| `variant_b` | tau x (1/K) sum_i \|<q\|psi_i>\|^2 = tau x <q\|rho\|q> (ours) | 10 |
| `variant_b_liu` | tau x \|(1/K) sum_i <psi_i\|q>\|^2: Liu et al.'s eq. 7 prototype with our shared softmax head (their eq. 8 normalises differently) | 10 |
| `variant_b_liu_renorm` | as B-Liu, prototype renormalised (study 07 only) | 10 |

## Results layout

```
results/
  00_archive_initial_runs/        old flat results, old paper outputs, code snapshot, retired files
  2026-12-06_1700/                one session = one dated run of the pipeline (India time)
    RESULTS.md                    every finished study's table on one page
    00_lr_check/ ... 08_entity_sensitivity/
      README.md                   question, what varies, what is fixed, how to read it
      results_table.md/.csv/.png  the readable table (mean (SD) across seeds)
      summary.csv                 one row per configuration: mean, SD, every seed
      paired.csv                  B vs rivals on identical episodes (01, 04)
      figures/                    PDF + PNG
      <run name>/                 result.json, train.log, model.pt
  scratch/                        smoke tests and ad-hoc runs
```

Run names state the real setting, e.g. `variant_b_5way1shot_q8_pca_seed0`,
`nearest_centroid_5way5shot_d8_lda_seed0`, `variant_b_5way5shot_q8_L8_in64_linear_seed1`.
No confidence intervals anywhere: mean, SD across seeds and every seed's score.

## Running

```bash
python -m unittest discover -s tests -v
python run_study.py --study all --dry-run                 # plan, counts, time estimate
python run_study.py --study 00 --jobs 4                   # creates results/<date_time>/
python run_study.py --study 01 --session <date_time> --jobs 4   # same session (resumes)
python run_study.py --study all --session <date_time> --jobs 4
python summarise.py results/<date_time>                   # rebuild every table
```

`00_lr_check` picks each method's learning rate on validation only; later
studies in that session read `00_lr_check/lr_choice.json`. A run is reused only
when its saved config matches exactly; a mismatch stops the driver. A run
needed by two studies is copied, not retrained. On macOS prefix long runs with
`caffeinate -i`.

Study 08 needs the variant embeddings first (on the Mac, internet needed):
`python make_variant_embeddings.py --mode no_tags` and `--mode masked`.
