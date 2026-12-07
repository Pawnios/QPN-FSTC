# QPN-FSTC: number of qubits x feature reduction

**Question.** How does QPN-FSTC change with the number of qubits, and does the feature reduction matter? Do query-support overlaps shrink towards 1/2^n as qubits grow (fidelity concentration)?

**What changes.** qubits 2, 4, 8, 10 (= input features); learned linear, PCA, LDA; 1/5-shot; seeds 0-4

**What stays fixed.** QPN-FSTC, 3 layers (depth 15), same episodes and training

**How to read it.** Qubit count and input width change together. Learned linear trains 780-3,900 parameters, PCA/LDA only 13-61 (circuit angles + temperature), so compare reductions with that in mind. overlaps/ holds |<q|psi>|^2 for same-class and other-class pairs of the seed-0, 1-shot models: if both shrink to the 1/2^n level and become alike, overlaps concentrate.

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (120 runs) holding result.json, train.log and model.pt.
