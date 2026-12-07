# Widening the input to 64 features

**Question.** Does a wider input help the quantum model as it helps the classical one?

**What changes.** input features 8 vs 64: QPN-FSTC and B-Liu read 64 features with 8 qubits x 8 layers (8 new features per layer); classical ProtoNet at 8-d and 64-d; 1/5-shot; seeds 0-4

**What stays fixed.** learned linear reduction, training protocol

**How to read it.** 64 inputs need 8 layers, so the circuit depth also changes (15 -> 40). Compare with the 8-feature rows of the main comparison.

**Files.** results_table.md/.png (the table), overview_table.md, summary.csv (every seed), figures/ (graphs), and one folder per training run (60 runs) holding result.json, train.log and model.pt.
