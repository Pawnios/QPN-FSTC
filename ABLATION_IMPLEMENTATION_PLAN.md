# QPN-FSTC ablation implementation guide

**Status:** Implementation checked and execution authorized on 2026-10-27. The 10-qubit pilot is complete; the full sweep is in progress.

This document records the agreed experimental scope and a checklist to update as work is completed. It describes the repository as inspected on 2026-10-27. A checked box means the corresponding work has been completed and verified, not merely started.

## 1. Research question and experiment scope

Study how few-shot setting, qubit count, and the method used to compress sentence embeddings affect the `variant_b` quantum prototypical network on FewRel. Keep the episode protocol and evaluation data matched across methods. Preserve the existing `variant_b_liu` and classical baselines for context; the requested new factorial sweep is for `variant_b`.

| Factor | Main-sweep values |
| --- | --- |
| Task | 5-way 1-shot; 5-way 5-shot |
| Qubits and circuit input width | 2, 4, 8, 10 |
| Reduction from 384 MiniLM features | Learned linear projection; PCA; LDA |
| Random seeds | 0, 1, 2 |

The full proposed grid is 2 x 4 x 3 x 3 = **72 runs**. Use the existing protocol of 5 query sentences per class, 5,000 training episodes, 300 fixed validation episodes, 1,000 fixed test episodes, three circuit layers, and validation-based checkpoint selection unless a pilot reveals a reason to revise it. If the protocol changes, record that change before comparing results. Do not label the entire 52-relation training split as a "52-way" episode: every sampled task contains five relations.

## 2. Baseline verified before these edits

- `prepare_data.py` downloads FewRel, converts each sentence and entity pair into text, and caches a frozen `all-MiniLM-L6-v2` embedding of length 384. The metadata contains 52 training, 12 validation, and 16 test relations; the saved splits are relation-disjoint. Validation and test episode files already exist for both 1-shot and 5-shot, with five query sentences per relation. Support and query examples do not overlap within an episode.
- `qpn.py` samples fresh 5-way training episodes, evaluates on the saved fixed validation/test episodes, and trains with cross-entropy and Adam. Its default quantum model uses a bias-free learned 384-to-8 linear projection, `pi * tanh` angle mapping, and three PennyLane `default.qubit` layers. Each layer applies data `RY`, trainable `RY`/`RZ`, and a CNOT brick wall. The same input angles are re-uploaded by default.
- The attached algorithm image is a correct high-level description of **`variant_b` at eight qubits**. The diagram's data angles and trainable circuit parameters should be labeled separately. Its density-matrix prototype is computed without constructing a matrix: `mean_i |<q|psi_i>|^2`. This is exactly `<q|rho_c|q>` for `rho_c = mean_i |psi_i><psi_i|` in this pure-state simulation. `variant_b_liu` instead squares the mean complex amplitude.
- The original main runs covered 5-way 1-shot and 5-way 5-shot at eight qubits. The original optional ablation block specified 4, 6, and 10 qubits for `variant_b` 1-shot seed 0, but its saved results contained only eight-qubit `variant_b` runs. Two qubits, PCA, and LDA were absent. Six qubits is outside the requested new main grid.
- Before these edits, `summarise.py` and `figures.py` did not distinguish reduction methods. The revised loaders now keep them separate.

## 3. Decisions to preserve during implementation

1. **Keep matrix-free density-matrix scoring for the main sweep.** It is mathematically exact for the present pure-state model and avoids allocating a full `2^n x 2^n` matrix for each class. Add a small explicit-matrix equivalence check at 2 and 4 qubits, covering both 1-shot and 5-shot and comparing scores and gradients. Do not switch the 72-run sweep to explicit matrices solely for terminology. If a later experiment models noisy or mixed states, revisit this decision and describe its different simulator and cost.
2. **Fit reducers only on the training split.** Fit PCA to normalized training sentence embeddings; fit LDA to those embeddings and their training-relation labels. Do not use validation or test embeddings/labels to fit reducers, tune their scaling, or choose components. There are 52 training relations, so the usual LDA limit of 51 components does not prevent the requested 2/4/8/10-dimensional outputs.
3. **Use a consistent angle-input policy.** PCA/LDA outputs need train-only scaling before `pi * tanh`; raw component scales may otherwise confound the comparison. Define and save the scaling rule, fit its parameters on training embeddings, and apply it unchanged to all splits. Avoid computing statistics from one episode's support and query together.
4. **Explain the comparison correctly.** The current linear reduction is learned jointly with the circuit, whereas PCA and LDA will be fitted once and frozen. LDA uses training labels; PCA does not. Record parameter counts and this distinction in the results notes. The qubit-count sweep also changes the number of classical features passed to the circuit, so describe it as a joint qubit/input-width ablation, not as an isolated test of qubits alone.
5. **Keep validation for selection and test for reporting.** Reuse the same fixed episodes for matched configurations. Select checkpoints by validation accuracy; report test accuracy once per completed run. Seeds govern training sampling and initialization. Do not use test outcomes to select a reducer, qubit count, or checkpoint for the headline comparison.

## 4. Implementation checklist

### A. Baseline and data checks

- [x] Record a baseline inventory of existing result JSON files and configurations before any edits. Mark which eight-qubit learned-linear runs can be reused only after confirming that the refactor reproduces their exact protocol.
- [x] Confirm the cached embeddings, metadata, and four fixed episode files have the expected shapes and relation-disjoint splits; add a lightweight validation command or check so a mismatched cache fails clearly.
- [x] Make the 5-way, five-query setting explicit and validate it when loading fixed episodes. Changing `--n_way` or `--n_query` in `qpn.py` alone must not silently mismatch the pre-generated evaluation files.

### B. Reduction methods

- [x] Add an explicit reduction selector such as `--reduction {learned_linear,pca,lda}` to `qpn.py`, defaulting to `learned_linear` to preserve old behavior.
- [x] Keep the current bias-free `nn.Linear(384, n_qubits)` and `pi * tanh` path unchanged for `learned_linear`.
- [x] Add PCA fitting and transformation from normalized 384-dimensional training embeddings to exactly `n_qubits` components. Save enough metadata or fitted parameters to reproduce the transformation.
- [x] Add LDA fitting using only training-relation labels, transforming to exactly `n_qubits` components. Save the relation-to-label mapping and fitted transformation metadata.
- [x] Apply the same documented train-only scaling policy to PCA/LDA outputs before angle mapping; verify finite outputs and sensible angle ranges. Keep the MiniLM encoder frozen for every method.
- [x] Add `scikit-learn` as an explicit dependency if used for PCA/LDA; record its version with run metadata. Do not rely on an incidental transitive installation.

### C. Quantum scoring and correctness

- [x] Retain the existing `variant_b` overlap-based density-matrix score as the production path.
- [x] Add a focused equivalence check that explicitly builds `rho_c` only in a small test, compares `q† rho_c q` with mean squared overlaps, and checks parameter gradients within a stated tolerance. Keep the test separate from full-sweep timing.
- [x] Confirm 2-qubit ring CNOT connectivity and the PennyLane QNode work with batch sizes for both shots. Verify all requested widths return the expected state size `2^n` and finite gradients.

### D. Sweep and result recording

- [x] Update `run_final.sh` so its requested ablation mode runs 2, 4, 8, and 10 qubits for both shots and all three reductions, with seeds 0/1/2. Keep the main existing baseline grid available. Update `run_all.sh` or retire its divergent ablation block so two scripts do not advertise conflicting grids.
- [x] Put reduction, method, qubits, shot, layer count, seed, and relevant protocol settings in each result filename or metadata. Do not overwrite existing JSON files. Make resuming depend on an exact configuration match, not merely a filename's existence.
- [x] Update `summarise.py` and any figure loaders that read new runs so PCA/LDA and learned-linear records cannot be pooled under the same key. A polished table or new figures are not required for this phase.
- [x] Generate one plain repository log, `results/ablation_log.csv`, from per-run JSON. Include configuration, trainable parameter count, best validation accuracy, test accuracy and confidence interval, run time, status, and the source JSON path. Regenerate deterministically so restarting a sweep cannot duplicate rows. Keep the detailed JSON files as the source of truth.
- [x] Note missing, failed, or skipped configurations explicitly rather than treating them as zero accuracy or completed runs.

### E. Verification and execution, after review

- [x] Run a short smoke test for each reduction method at the smallest width and for both shot settings. Check data isolation, dimensions, scores, backward pass, and result metadata.
- [x] Run a short 10-qubit 1-shot and 5-shot pilot to measure actual speed and memory before launching all 72 runs.
- [x] Execute the full matrix-free sweep, filling the log as runs finish. Check that every completed configuration has three seeds and the intended 1,000 fixed test episodes.
- [x] Inspect the recorded grid for missing combinations and protocol mismatches; rerun only incomplete configurations. Record any deviations from this guide and their reasons.
- [x] Update the README with the final run command, reducer definitions, and limitations of the comparison. Correct the stale `--self_check` example in `start.md` if that file remains part of the workflow.

Implementation check: unit checks passed for PCA/LDA train-only fitting and
matrix-free versus explicit density-matrix scores and gradients. Short PennyLane
training/evaluation checks passed for both shot settings with all three reducer
choices at two qubits, and for the requested wider circuits. These tiny checks
were written under `/private/tmp/qpn_smoke` and are not reported as research
results. The deterministic log initially showed **6 matching historical runs**
and **66 pending configurations** before the sweep. The 10-qubit pilots took
about 8 seconds (1-shot) and 11 seconds (5-shot) for 100 training episodes;
the measured 5-shot peak process memory was about 777 MiB. Pilot results live
under `/private/tmp/qpn_pilot` and are not research results. The full sweep
finished with **72 complete, 0 pending, 0 failed, and 0 configuration
mismatches**. All 24 settings have three seeds, and every JSON records 1,000
test episodes. The log regenerated byte-for-byte identically from the JSON
results. After the first 31 runs, the remaining runs used `--jobs 3` to train
independent configurations concurrently; this changed scheduling, not the
experiment protocol. Explicit training relation-to-label metadata was added
to the PCA/LDA records after training without changing scores. No other
deviation from the planned grid was needed.

## 5. Runtime and resource planning

Existing eight-qubit `variant_b` result files record roughly two minutes for a 5,000-episode 1-shot run and roughly 2.5–3 minutes for a 5-shot run, including validation and test. Budget approximately **3–6 hours serially** for the 72-run matrix-free sweep on similar hardware; this is provisional until the 10-qubit pilot. Some six existing eight-qubit learned-linear runs may be reusable if their settings remain identical.

An explicit-density-matrix sweep is **not in scope**. A prior unbenchmarked planning range was 8–24 hours, potentially longer with naive code or gradient-memory pressure. At 10 qubits, one complex128 `1024 x 1024` density matrix is about 16 MiB per class, or about 80 MiB for five classes before autograd intermediates. The small equivalence check does not materially affect sweep time.

## 6. Completion criteria

The work is complete when all requested 5-way shot/qubit/reduction combinations have a valid three-seed result or a clearly logged reason they could not run; the density-matrix identity check passes; reducers demonstrably fit training data only; no old results were overwritten or mixed into the new grid; and `results/ablation_log.csv` can be regenerated from the detailed JSON files. Do not interpret a run as evidence of a quantum advantage merely because it beats one classical baseline; retain the existing classical and Liu-style comparisons when writing research conclusions.
