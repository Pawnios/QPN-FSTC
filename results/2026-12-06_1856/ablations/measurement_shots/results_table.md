### Finite measurement shots (hardware-noise check)

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method | 5-way setting | Reduction | 100 | 1,000 | 10,000 | exact |
|:---|:---|:---|---:|---:|---:|---:|
| QPN-FSTC (Variant B, ours) | 1-shot | Learned linear | 58.3% (0.2) | 60.7% (0.4) | 60.9% (0.4) | **60.9% (0.4)** |
| QPN-FSTC (Variant B, ours) | 1-shot | PCA | 21.4% (0.2) | 23.6% (0.4) | 26.3% (0.1) | **29.0% (0.2)** |
| QPN-FSTC (Variant B, ours) | 1-shot | LDA | 22.4% (0.2) | 25.2% (0.3) | 29.1% (0.2) | **32.9% (0.6)** |
| QPN-FSTC (Variant B, ours) | 5-shot | Learned linear | 67.2% (0.5) | 68.1% (0.5) | 68.2% (0.5) | **68.2% (0.5)** |
| QPN-FSTC (Variant B, ours) | 5-shot | PCA | 23.5% (0.2) | 28.8% (0.2) | 35.7% (0.3) | **40.2% (0.2)** |
| QPN-FSTC (Variant B, ours) | 5-shot | LDA | 25.6% (0.4) | 33.8% (0.6) | 42.2% (0.6) | **46.7% (0.5)** |
| Variant B-Liu (amplitude average) | 1-shot | Learned linear | 53.6% (0.6) | 60.0% (0.3) | 60.8% (0.3) | **60.9% (0.4)** |
| Variant B-Liu (amplitude average) | 1-shot | PCA | 22.4% (0.2) | 26.7% (0.4) | 28.7% (0.3) | **29.0% (0.2)** |
| Variant B-Liu (amplitude average) | 1-shot | LDA | 23.6% (0.4) | 29.7% (0.5) | 32.5% (0.6) | **32.9% (0.6)** |
| Variant B-Liu (amplitude average) | 5-shot | Learned linear | 64.6% (0.5) | 67.3% (0.5) | 67.6% (0.5) | **67.6% (0.5)** |
| Variant B-Liu (amplitude average) | 5-shot | PCA | 23.9% (0.3) | 30.7% (0.2) | 34.1% (0.3) | **34.6% (0.3)** |
| Variant B-Liu (amplitude average) | 5-shot | LDA | 26.7% (0.3) | 37.0% (0.7) | 40.9% (0.6) | **41.5% (0.5)** |
