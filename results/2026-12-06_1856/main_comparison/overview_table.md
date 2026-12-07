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
