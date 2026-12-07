### Entity names in the text (shortcut check)

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method | 5-way setting | Text given to encoder | Learned linear | PCA | LDA |
|:---|:---|:---|---:|---:|---:|
| Nearest centroid (no training) | 1-shot | with entity names | — | 51.6% | **55.5%** |
| Nearest centroid (no training) | 1-shot | no entity tags | — | 50.1% | **55.6%** |
| Nearest centroid (no training) | 1-shot | entities masked | — | 50.1% | **54.8%** |
| Nearest centroid (no training) | 5-shot | with entity names | — | 66.5% | **67.9%** |
| Nearest centroid (no training) | 5-shot | no entity tags | — | 64.8% | **67.9%** |
| Nearest centroid (no training) | 5-shot | entities masked | — | 64.4% | **66.6%** |
| Classical ProtoNet (Euclidean) | 1-shot | with entity names | **61.1% (0.2)** | — | — |
| Classical ProtoNet (Euclidean) | 1-shot | no entity tags | **60.5% (0.4)** | — | — |
| Classical ProtoNet (Euclidean) | 1-shot | entities masked | **58.7% (0.7)** | — | — |
| Classical ProtoNet (Euclidean) | 5-shot | with entity names | **72.7% (0.5)** | — | — |
| Classical ProtoNet (Euclidean) | 5-shot | no entity tags | **72.5% (0.4)** | — | — |
| Classical ProtoNet (Euclidean) | 5-shot | entities masked | **69.9% (0.4)** | — | — |
| QPN-FSTC (Variant B, ours) | 1-shot | with entity names | **60.9% (0.4)** | — | — |
| QPN-FSTC (Variant B, ours) | 1-shot | no entity tags | **60.4% (0.6)** | — | — |
| QPN-FSTC (Variant B, ours) | 1-shot | entities masked | **58.2% (0.7)** | — | — |
| QPN-FSTC (Variant B, ours) | 5-shot | with entity names | **68.2% (0.5)** | — | — |
| QPN-FSTC (Variant B, ours) | 5-shot | no entity tags | **68.4% (0.4)** | — | — |
| QPN-FSTC (Variant B, ours) | 5-shot | entities masked | **66.6% (0.8)** | — | — |
