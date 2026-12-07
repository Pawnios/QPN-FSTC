### Main comparison: 7 methods x 3 feature reductions (8 features)

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method | 5-way setting | Qubits | Learned linear | PCA | LDA |
|:---|:---|:---|---:|---:|---:|
| Nearest centroid (no training) | 1-shot | - | — | 51.6% | **55.5%** |
| Nearest centroid (no training) | 5-shot | - | — | 66.5% | **67.9%** |
| Classical ProtoNet (Euclidean) | 1-shot | - | **61.1% (0.2)** | 51.6% (0.0) | 55.5% (0.0) |
| Classical ProtoNet (Euclidean) | 5-shot | - | **72.7% (0.5)** | 66.5% (0.0) | 67.9% (0.0) |
| Classical ProtoNet (cosine) | 1-shot | - | **60.7% (0.8)** | 52.9% (0.0) | 56.9% (0.0) |
| Classical ProtoNet (cosine) | 5-shot | - | **71.1% (1.2)** | 65.2% (0.0) | 66.0% (0.0) |
| Circuit-bypass control | 1-shot | - | **59.9% (1.4)** | 57.2% (0.4) | 58.2% (0.4) |
| Circuit-bypass control | 5-shot | - | **71.2% (0.6)** | 69.1% (0.3) | 68.3% (0.2) |
| Variant A (measurement space) | 1-shot | 8 | **56.6% (0.5)** | 21.6% (0.6) | 23.8% (1.7) |
| Variant A (measurement space) | 5-shot | 8 | **67.7% (1.4)** | 26.6% (1.3) | 28.6% (1.2) |
| QPN-FSTC (Variant B, ours) | 1-shot | 8 | **60.9% (0.4)** | 29.0% (0.2) | 32.9% (0.6) |
| QPN-FSTC (Variant B, ours) | 5-shot | 8 | **68.2% (0.5)** | 40.2% (0.2) | 46.7% (0.5) |
| Variant B-Liu (amplitude average) | 1-shot | 8 | **60.9% (0.4)** | 29.0% (0.2) | 32.9% (0.6) |
| Variant B-Liu (amplitude average) | 5-shot | 8 | **67.6% (0.5)** | 34.6% (0.3) | 41.5% (0.5) |
