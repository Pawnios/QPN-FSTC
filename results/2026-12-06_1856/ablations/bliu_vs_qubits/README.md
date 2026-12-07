# QPN-FSTC vs B-Liu (and classical, bypass) across qubit counts

**Question.** Does QPN-FSTC's advantage over Liu et al.'s amplitude-average prototype grow with qubits?

**What changes.** method: QPN-FSTC, B-Liu, classical Euclidean, circuit bypass; width 2, 4, 8, 10; 1/5-shot; seeds 0-4

**What stays fixed.** learned linear reduction, 3 layers

**How to read it.** At 1-shot QPN-FSTC and B-Liu are mathematically identical, so the 1-shot rows must match. The bypass layer has n x n parameters (4/16/64/100) against 6n+1 for the circuit, so it is parameter-matched only near 8.

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (160 runs) holding result.json, train.log and model.pt.
