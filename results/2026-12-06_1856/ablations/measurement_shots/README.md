# Finite measurement shots (hardware-noise check)

**Question.** If overlaps were measured on hardware instead of computed exactly, which prototype degrades more gracefully: QPN-FSTC (swap test) or B-Liu (Hadamard test)?

**What changes.** measurement shots per overlap: 100, 1,000, 10,000, and exact

**What stays fixed.** the trained main-comparison models (8 qubits, all 3 reductions, 5 seeds); no retraining

**How to read it.** Both methods spend the same number of measurements per (query, support) pair. Read along a row: how fast does accuracy approach the exact column?

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (0 runs) holding result.json, train.log and model.pt.
