# Main comparison: 7 methods x 3 feature reductions (8 features)

**Question.** How does QPN-FSTC compare with the other quantum and classical methods when every method sees the same 8 features, and does the feature reduction matter?

**What changes.** method (7); feature reduction: learned linear, PCA, LDA (the columns of the table, i.e. the feature-reduction ablation); 1-shot and 5-shot; seeds 0-4

**What stays fixed.** 8 features (8 qubits, 3 layers, circuit depth 15 for the quantum methods); 5-way, 5 queries per class; 5,000 training episodes; the same 1,000 test episodes

**How to read it.** Read across a row to see the effect of the feature reduction for one method; read down a column to compare methods. Nearest centroid trains nothing, so it has no learned-linear cell and one run per cell. With PCA or LDA the classical Euclidean and cosine models have only the temperature left to train, which never changes the winning class, so those cells equal nearest centroid (with the same distance). Trainable parameters with PCA/LDA: quantum methods 49, bypass 65, classical 1, nearest centroid 0. paired.csv compares QPN-FSTC with B-Liu, bypass, classical Euclidean and Variant A on the same episodes.

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (184 runs) holding result.json, train.log and model.pt.
