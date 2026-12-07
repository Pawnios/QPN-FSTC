# Learning-rate choice (validation only)

**Question.** Which learning rate should each trained method use?

**What changes.** learning rate 0.001, 0.005, 0.01; the 6 trained methods; 1-shot and 5-shot

**What stays fixed.** 8 features (8 qubits), learned linear reduction, 3 layers, seed 0, 5,000 training episodes

**How to read it.** The table shows the best validation accuracy. For each method, the learning rate with the highest mean over both shots is written to lr_choice.json and used by every other experiment. Test accuracy plays no part in the choice.

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (36 runs) holding result.json, train.log and model.pt.
