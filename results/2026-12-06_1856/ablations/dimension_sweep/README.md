# Nearest centroid vs number of dimensions (no training)

**Question.** How much accuracy is lost purely by compressing the 384 numbers to fewer?

**What changes.** PCA dimensions 2, 4, 8, 10, 16, 32, 64, 128, 384; plain PCA and z-scored PCA

**What stays fixed.** nearest centroid, PCA fitted on training sentences only, the same 1,000 test episodes

**How to read it.** Deterministic, so one number per cell. PCA-384 equals the raw embeddings. 'PCA, z-scored' is what the PCA-based models in the other experiments receive.

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (0 runs) holding result.json, train.log and model.pt.
