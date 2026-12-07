# Results 2026-12-06_1856

Every experiment's table. Full numbers (every seed) are in each folder's summary.csv; figures in its figures/ folder.

## learning_rate

### Learning-rate choice (validation only)

Best validation accuracy (seed 0). Bold = best in the row.

| Method | 5-way setting | 0.001 | 0.005 | 0.01 |
|:---|:---|---:|---:|---:|
| Classical ProtoNet (Euclidean) | 1-shot | 56.0% | **56.8%** | 56.0% |
| Classical ProtoNet (Euclidean) | 5-shot | 72.1% | **72.4%** | 70.3% |
| Classical ProtoNet (cosine) | 1-shot | **56.4%** | 56.2% | 56.3% |
| Classical ProtoNet (cosine) | 5-shot | 68.5% | **69.6%** | 69.2% |
| Circuit-bypass control | 1-shot | 54.3% | 55.3% | **55.7%** |
| Circuit-bypass control | 5-shot | 67.5% | 68.8% | **70.6%** |
| Variant A (measurement space) | 1-shot | **53.3%** | 45.9% | 45.8% |
| Variant A (measurement space) | 5-shot | **64.7%** | 63.1% | 57.6% |
| QPN-FSTC (Variant B, ours) | 1-shot | **56.5%** | 53.5% | 49.7% |
| QPN-FSTC (Variant B, ours) | 5-shot | **68.2%** | 68.0% | 64.5% |
| Variant B-Liu (amplitude average) | 1-shot | **56.5%** | 53.5% | 49.7% |
| Variant B-Liu (amplitude average) | 5-shot | **67.5%** | 67.1% | 64.7% |


## main_comparison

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


### Main comparison: 7 methods x 3 feature reductions (8 features)

```
method                             shot    reduction       lr     acc %  seed sd  seeds  params  dim  qubits  depth  2q
-----------------------------------------------------------------------------------------------------------------------
Nearest centroid (no training)     1-shot  PCA             0.005  51.56        -      1       0    8       -      -   -
Nearest centroid (no training)     1-shot  LDA             0.005  55.54        -      1       0    8       -      -   -
Nearest centroid (no training)     5-shot  PCA             0.005  66.50        -      1       0    8       -      -   -
Nearest centroid (no training)     5-shot  LDA             0.005  67.92        -      1       0    8       -      -   -
Classical ProtoNet (Euclidean)     1-shot  Learned linear  0.005  61.10     0.21      5    3073    8       -      -   -
Classical ProtoNet (Euclidean)     1-shot  PCA             0.005  51.56     0.00      5       1    8       -      -   -
Classical ProtoNet (Euclidean)     1-shot  LDA             0.005  55.54     0.00      5       1    8       -      -   -
Classical ProtoNet (Euclidean)     5-shot  Learned linear  0.005  72.68     0.50      5    3073    8       -      -   -
Classical ProtoNet (Euclidean)     5-shot  PCA             0.005  66.50     0.00      5       1    8       -      -   -
Classical ProtoNet (Euclidean)     5-shot  LDA             0.005  67.92     0.00      5       1    8       -      -   -
Classical ProtoNet (cosine)        1-shot  Learned linear  0.005  60.74     0.79      5    3073    8       -      -   -
Classical ProtoNet (cosine)        1-shot  PCA             0.005  52.92     0.00      5       1    8       -      -   -
Classical ProtoNet (cosine)        1-shot  LDA             0.005  56.91     0.00      5       1    8       -      -   -
Classical ProtoNet (cosine)        5-shot  Learned linear  0.005  71.15     1.17      5    3073    8       -      -   -
Classical ProtoNet (cosine)        5-shot  PCA             0.005  65.18     0.00      5       1    8       -      -   -
Classical ProtoNet (cosine)        5-shot  LDA             0.005  65.99     0.00      5       1    8       -      -   -
Circuit-bypass control             1-shot  Learned linear  0.01   59.93     1.38      5    3137    8       -      -   -
Circuit-bypass control             1-shot  PCA             0.01   57.24     0.41      5      65    8       -      -   -
Circuit-bypass control             1-shot  LDA             0.01   58.24     0.37      5      65    8       -      -   -
Circuit-bypass control             5-shot  Learned linear  0.01   71.19     0.62      5    3137    8       -      -   -
Circuit-bypass control             5-shot  PCA             0.01   69.15     0.25      5      65    8       -      -   -
Circuit-bypass control             5-shot  LDA             0.01   68.28     0.21      5      65    8       -      -   -
Variant A (measurement space)      1-shot  Learned linear  0.001  56.59     0.52      5    3121    8       8     15  24
Variant A (measurement space)      1-shot  PCA             0.001  21.59     0.62      5      49    8       8     15  24
Variant A (measurement space)      1-shot  LDA             0.001  23.84     1.74      5      49    8       8     15  24
Variant A (measurement space)      5-shot  Learned linear  0.001  67.68     1.41      5    3121    8       8     15  24
Variant A (measurement space)      5-shot  PCA             0.001  26.62     1.28      5      49    8       8     15  24
Variant A (measurement space)      5-shot  LDA             0.001  28.62     1.24      5      49    8       8     15  24
QPN-FSTC (Variant B, ours)         1-shot  Learned linear  0.001  60.93     0.38      5    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         1-shot  PCA             0.001  29.04     0.23      5      49    8       8     15  24
QPN-FSTC (Variant B, ours)         1-shot  LDA             0.001  32.90     0.61      5      49    8       8     15  24
QPN-FSTC (Variant B, ours)         5-shot  Learned linear  0.001  68.22     0.45      5    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         5-shot  PCA             0.001  40.19     0.17      5      49    8       8     15  24
QPN-FSTC (Variant B, ours)         5-shot  LDA             0.001  46.72     0.46      5      49    8       8     15  24
Variant B-Liu (amplitude average)  1-shot  Learned linear  0.001  60.93     0.38      5    3121    8       8     15  24
Variant B-Liu (amplitude average)  1-shot  PCA             0.001  29.04     0.23      5      49    8       8     15  24
Variant B-Liu (amplitude average)  1-shot  LDA             0.001  32.90     0.61      5      49    8       8     15  24
Variant B-Liu (amplitude average)  5-shot  Learned linear  0.001  67.65     0.48      5    3121    8       8     15  24
Variant B-Liu (amplitude average)  5-shot  PCA             0.001  34.59     0.32      5      49    8       8     15  24
Variant B-Liu (amplitude average)  5-shot  LDA             0.001  41.53     0.49      5      49    8       8     15  24
```


## ablations/bliu_vs_qubits

### QPN-FSTC vs B-Liu (and classical, bypass) across qubit counts

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method | 5-way setting | Input features | Learned linear |
|:---|:---|:---|---:|
| Classical ProtoNet (Euclidean) | 1-shot | 2 | 46.6% (1.1) |
| Classical ProtoNet (Euclidean) | 1-shot | 4 | 57.5% (0.3) |
| Classical ProtoNet (Euclidean) | 1-shot | 8 | 61.1% (0.2) |
| Classical ProtoNet (Euclidean) | 1-shot | 10 | 62.1% (0.4) |
| Classical ProtoNet (Euclidean) | 5-shot | 2 | 55.8% (0.9) |
| Classical ProtoNet (Euclidean) | 5-shot | 4 | 67.2% (0.6) |
| Classical ProtoNet (Euclidean) | 5-shot | 8 | 72.7% (0.5) |
| Classical ProtoNet (Euclidean) | 5-shot | 10 | 74.2% (0.4) |
| Circuit-bypass control | 1-shot | 2 | 47.3% (1.6) |
| Circuit-bypass control | 1-shot | 4 | 56.7% (1.4) |
| Circuit-bypass control | 1-shot | 8 | 59.9% (1.4) |
| Circuit-bypass control | 1-shot | 10 | 60.7% (1.3) |
| Circuit-bypass control | 5-shot | 2 | 54.1% (0.7) |
| Circuit-bypass control | 5-shot | 4 | 65.8% (0.7) |
| Circuit-bypass control | 5-shot | 8 | 71.2% (0.6) |
| Circuit-bypass control | 5-shot | 10 | 71.9% (1.3) |
| QPN-FSTC (Variant B, ours) | 1-shot | 2 | 47.6% (1.6) |
| QPN-FSTC (Variant B, ours) | 1-shot | 4 | 57.1% (0.5) |
| QPN-FSTC (Variant B, ours) | 1-shot | 8 | 60.9% (0.4) |
| QPN-FSTC (Variant B, ours) | 1-shot | 10 | 62.0% (0.7) |
| QPN-FSTC (Variant B, ours) | 5-shot | 2 | 54.9% (2.1) |
| QPN-FSTC (Variant B, ours) | 5-shot | 4 | 64.6% (0.7) |
| QPN-FSTC (Variant B, ours) | 5-shot | 8 | 68.2% (0.5) |
| QPN-FSTC (Variant B, ours) | 5-shot | 10 | 69.0% (0.6) |
| Variant B-Liu (amplitude average) | 1-shot | 2 | 47.6% (1.6) |
| Variant B-Liu (amplitude average) | 1-shot | 4 | 57.1% (0.5) |
| Variant B-Liu (amplitude average) | 1-shot | 8 | 60.9% (0.4) |
| Variant B-Liu (amplitude average) | 1-shot | 10 | 62.0% (0.7) |
| Variant B-Liu (amplitude average) | 5-shot | 2 | 53.9% (1.6) |
| Variant B-Liu (amplitude average) | 5-shot | 4 | 64.3% (0.8) |
| Variant B-Liu (amplitude average) | 5-shot | 8 | 67.6% (0.5) |
| Variant B-Liu (amplitude average) | 5-shot | 10 | 68.2% (0.4) |


## ablations/circuit_parts

### Circuit parts: entanglement, re-uploading, depth, renormalised B-Liu

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method / circuit | 5-way setting | Qubits | Learned linear |
|:---|:---|:---|---:|
| QPN-FSTC, 1 layer | 1-shot | 8 | 61.4% (0.4) |
| QPN-FSTC, 1 layer | 5-shot | 8 | 68.6% (0.4) |
| QPN-FSTC, 2 layers | 1-shot | 8 | 61.1% (0.7) |
| QPN-FSTC, 2 layers | 5-shot | 8 | 68.3% (0.4) |
| QPN-FSTC, full circuit (3 layers) | 1-shot | 8 | 60.9% (0.4) |
| QPN-FSTC, full circuit (3 layers) | 5-shot | 8 | 68.2% (0.5) |
| QPN-FSTC, no entanglement | 1-shot | 8 | 60.6% (0.2) |
| QPN-FSTC, no entanglement | 5-shot | 8 | 68.5% (0.4) |
| QPN-FSTC, no re-uploading | 1-shot | 8 | 61.4% (0.4) |
| QPN-FSTC, no re-uploading | 5-shot | 8 | 68.6% (0.4) |
| Variant B-Liu (amplitude average) | 1-shot | 8 | 60.9% (0.4) |
| Variant B-Liu (amplitude average) | 5-shot | 8 | 67.6% (0.5) |
| Variant B-Liu, renormalised | 1-shot | 8 | 60.9% (0.4) |
| Variant B-Liu, renormalised | 5-shot | 8 | 71.7% (0.6) |


## ablations/dimension_sweep

### Nearest centroid vs number of dimensions (no training)

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method | 5-way setting | Dimensions | PCA | PCA, z-scored |
|:---|:---|:---|---:|---:|
| Nearest centroid (no training) | 1-shot | 2 | **44.8%** | 44.8% |
| Nearest centroid (no training) | 1-shot | 4 | **53.3%** | 53.0% |
| Nearest centroid (no training) | 1-shot | 8 | **53.9%** | 51.5% |
| Nearest centroid (no training) | 1-shot | 10 | **55.3%** | 53.2% |
| Nearest centroid (no training) | 1-shot | 16 | **57.3%** | 54.5% |
| Nearest centroid (no training) | 1-shot | 32 | **59.4%** | 55.2% |
| Nearest centroid (no training) | 1-shot | 64 | **61.4%** | 55.5% |
| Nearest centroid (no training) | 1-shot | 128 | **63.5%** | 55.4% |
| Nearest centroid (no training) | 1-shot | 384 | **64.2%** | 47.2% |
| Nearest centroid (no training) | 5-shot | 2 | **51.8%** | 51.7% |
| Nearest centroid (no training) | 5-shot | 4 | **64.7%** | 64.5% |
| Nearest centroid (no training) | 5-shot | 8 | **67.8%** | 66.5% |
| Nearest centroid (no training) | 5-shot | 10 | **70.3%** | 69.4% |
| Nearest centroid (no training) | 5-shot | 16 | **73.5%** | 71.4% |
| Nearest centroid (no training) | 5-shot | 32 | **76.1%** | 73.3% |
| Nearest centroid (no training) | 5-shot | 64 | **78.2%** | 74.6% |
| Nearest centroid (no training) | 5-shot | 128 | **79.5%** | 74.4% |
| Nearest centroid (no training) | 5-shot | 384 | **80.1%** | 70.5% |


## ablations/entity_names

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


## ablations/input_64

### Widening the input to 64 features

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method | 5-way setting | Input features | Learned linear |
|:---|:---|:---|---:|
| Classical ProtoNet (Euclidean) | 1-shot | 8 | 61.1% (0.2) |
| Classical ProtoNet (Euclidean) | 1-shot | 64 | 64.8% (0.4) |
| Classical ProtoNet (Euclidean) | 5-shot | 8 | 72.7% (0.5) |
| Classical ProtoNet (Euclidean) | 5-shot | 64 | 77.7% (0.5) |
| Classical ProtoNet (cosine) | 1-shot | 8 | 60.7% (0.8) |
| Classical ProtoNet (cosine) | 1-shot | 64 | 65.6% (0.6) |
| Classical ProtoNet (cosine) | 5-shot | 8 | 71.1% (1.2) |
| Classical ProtoNet (cosine) | 5-shot | 64 | 76.9% (0.6) |
| QPN-FSTC (Variant B, ours) | 1-shot | 64 | 65.0% (0.4) |
| QPN-FSTC (Variant B, ours) | 5-shot | 64 | 73.0% (0.2) |
| Variant B-Liu (amplitude average) | 1-shot | 64 | 65.0% (0.4) |
| Variant B-Liu (amplitude average) | 5-shot | 64 | 72.3% (0.2) |


## ablations/measurement_shots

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


## ablations/qubits_and_reduction

### QPN-FSTC: number of qubits x feature reduction

Test accuracy: mean over seeds (seed standard deviation); one number = a single deterministic run. Bold = best in the row.

| Method | 5-way setting | Qubits | Learned linear | PCA | LDA |
|:---|:---|:---|---:|---:|---:|
| QPN-FSTC (Variant B, ours) | 1-shot | 2 | **47.6% (1.6)** | 36.8% (0.3) | 40.8% (1.0) |
| QPN-FSTC (Variant B, ours) | 1-shot | 4 | **57.1% (0.5)** | 34.2% (0.3) | 35.1% (0.4) |
| QPN-FSTC (Variant B, ours) | 1-shot | 8 | **60.9% (0.4)** | 29.0% (0.2) | 32.9% (0.6) |
| QPN-FSTC (Variant B, ours) | 1-shot | 10 | **62.0% (0.7)** | 29.6% (0.5) | 33.4% (0.2) |
| QPN-FSTC (Variant B, ours) | 5-shot | 2 | **54.9% (2.1)** | 44.9% (0.9) | 49.0% (0.6) |
| QPN-FSTC (Variant B, ours) | 5-shot | 4 | **64.6% (0.7)** | 47.2% (0.4) | 49.0% (0.9) |
| QPN-FSTC (Variant B, ours) | 5-shot | 8 | **68.2% (0.5)** | 40.2% (0.2) | 46.7% (0.5) |
| QPN-FSTC (Variant B, ours) | 5-shot | 10 | **69.0% (0.6)** | 40.8% (0.3) | 47.9% (0.4) |

