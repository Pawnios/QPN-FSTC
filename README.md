# QPN-FSTC: quantum prototypical network for few-shot text classification

Few-shot relation classification on FewRel 1.0 (5-way, 1-shot and 5-shot).
Each sentence is turned into 384 numbers by a frozen MiniLM encoder, reduced
to 8 features (learned linear, PCA or LDA), and classified by comparing a
query with one prototype per class. QPN-FSTC encodes the features as quantum
states and uses the **density matrix of each class's support states** as the
prototype. It is compared with nearest centroid, classical prototypical
networks, a circuit-bypass control, a measurement-space quantum variant and
Liu et al.'s amplitude-average prototype, on the same 1,000 test episodes.

## How to run

```bash
source .venv/bin/activate
python -m unittest discover -s tests          # checks, a few seconds
caffeinate -i python run_experiments.py       # everything (macOS: caffeinate keeps it awake)
```

- `python run_experiments.py --resume` continues the latest results folder after an interruption.
- `python run_experiments.py --only main_comparison --resume` runs one experiment.
- `python run_experiments.py --dry-run` lists what would run and roughly how long.
- `python run_experiments.py --help` shows every option.

The entity-names ablation needs two extra text versions, built once (internet needed):
`python -m ablations.entity_names --build no_tags` and `... --build masked`.

## Where the results are

```
results/<date_time>/
  RESULTS.md                       every experiment's table on one page
  learning_rate/                   learning rate chosen per method (validation only)
  main_comparison/                 7 methods x learned linear / PCA / LDA
  ablations/
    qubits_and_reduction/          2-10 qubits x reduction, + quantum overlaps
    dimension_sweep/               nearest centroid at 2-384 dimensions
    bliu_vs_qubits/                QPN-FSTC vs Liu et al. across qubits
    input_64/                      64 input features instead of 8
    circuit_parts/                 no entanglement / no re-uploading / fewer layers
    entity_names/                  text with / without / masked entity names
    measurement_shots/             noisy measurements instead of exact overlaps
```

Every experiment folder has `README.md` (what it tests and how to read it),
`results_table.md` / `.png` (the table), `overview_table.md` (accuracy, seed SD,
parameters, qubits, depth, CNOTs), `summary.csv` (every seed's score),
`figures/` (PDF + PNG) and one folder per training run (`result.json`,
`train.log`, `model.pt`). Accuracy is the mean over 5 seeds with the seed
standard deviation. Old results are kept in `results/00_archive_initial_runs/`.

## Code

| File | What it does |
| --- | --- |
| `qpn_fstc.py` | **our method**: density-matrix prototype and fidelity score |
| `algorithm_variants/` | the methods we compare against, one file each: `nearest_centroid.py`, `classical_protonet.py`, `circuit_bypass.py`, `variant_a.py`, `variant_b_liu.py` |
| `quantum_circuit.py` | the one quantum circuit all quantum methods use |
| `feature_reduction.py` | learned linear / PCA / LDA (PCA and LDA fitted on training sentences only) |
| `training.py` | data, training, checkpoint choice and testing for one run |
| `experiments/` | `learning_rate.py`, `main_comparison.py`: what each runs, its table and figures |
| `ablations/` | one file per ablation: what it runs, its table, its figures and any extra analysis |
| `run_experiments.py` | runs everything and writes all tables and figures |
| `make_tables.py`, `make_figures.py` | table and figure helpers shared by all experiments |
| `prepare_data.py` | one-off: FewRel -> embeddings and fixed episodes in `data/` (already done) |
| `draw_circuit.py` | circuit diagram for the paper (needs reportlab) |
| `tests/` | the scoring maths and the train-only PCA/LDA fitting |
