### Entity names in the text (shortcut check)

```
method                          shot    reduction       lr     text               acc %  seed sd  seeds  params  dim  qubits  depth  2q
---------------------------------------------------------------------------------------------------------------------------------------
Nearest centroid (no training)  1-shot  PCA             0.005  with entity names  51.56        -      1       0    8       -      -   -
Nearest centroid (no training)  1-shot  PCA             0.005  no entity tags     50.09        -      1       0    8       -      -   -
Nearest centroid (no training)  1-shot  PCA             0.005  entities masked    50.06        -      1       0    8       -      -   -
Nearest centroid (no training)  1-shot  LDA             0.005  with entity names  55.54        -      1       0    8       -      -   -
Nearest centroid (no training)  1-shot  LDA             0.005  no entity tags     55.55        -      1       0    8       -      -   -
Nearest centroid (no training)  1-shot  LDA             0.005  entities masked    54.83        -      1       0    8       -      -   -
Nearest centroid (no training)  5-shot  PCA             0.005  with entity names  66.50        -      1       0    8       -      -   -
Nearest centroid (no training)  5-shot  PCA             0.005  no entity tags     64.81        -      1       0    8       -      -   -
Nearest centroid (no training)  5-shot  PCA             0.005  entities masked    64.42        -      1       0    8       -      -   -
Nearest centroid (no training)  5-shot  LDA             0.005  with entity names  67.92        -      1       0    8       -      -   -
Nearest centroid (no training)  5-shot  LDA             0.005  no entity tags     67.86        -      1       0    8       -      -   -
Nearest centroid (no training)  5-shot  LDA             0.005  entities masked    66.58        -      1       0    8       -      -   -
Classical ProtoNet (Euclidean)  1-shot  Learned linear  0.005  with entity names  61.10     0.21      5    3073    8       -      -   -
Classical ProtoNet (Euclidean)  1-shot  Learned linear  0.005  no entity tags     60.48     0.44      5    3073    8       -      -   -
Classical ProtoNet (Euclidean)  1-shot  Learned linear  0.005  entities masked    58.68     0.66      5    3073    8       -      -   -
Classical ProtoNet (Euclidean)  5-shot  Learned linear  0.005  with entity names  72.68     0.50      5    3073    8       -      -   -
Classical ProtoNet (Euclidean)  5-shot  Learned linear  0.005  no entity tags     72.54     0.41      5    3073    8       -      -   -
Classical ProtoNet (Euclidean)  5-shot  Learned linear  0.005  entities masked    69.90     0.44      5    3073    8       -      -   -
QPN-FSTC (Variant B, ours)      1-shot  Learned linear  0.001  with entity names  60.93     0.38      5    3121    8       8     15  24
QPN-FSTC (Variant B, ours)      1-shot  Learned linear  0.001  no entity tags     60.36     0.57      5    3121    8       8     15  24
QPN-FSTC (Variant B, ours)      1-shot  Learned linear  0.001  entities masked    58.18     0.73      5    3121    8       8     15  24
QPN-FSTC (Variant B, ours)      5-shot  Learned linear  0.001  with entity names  68.22     0.45      5    3121    8       8     15  24
QPN-FSTC (Variant B, ours)      5-shot  Learned linear  0.001  no entity tags     68.44     0.35      5    3121    8       8     15  24
QPN-FSTC (Variant B, ours)      5-shot  Learned linear  0.001  entities masked    66.59     0.76      5    3121    8       8     15  24
```
