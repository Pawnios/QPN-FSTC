### Learning-rate choice (validation only)

```
method                             shot    lr     acc %  seed sd  seeds  params  dim  qubits  depth  2q
-------------------------------------------------------------------------------------------------------
Classical ProtoNet (Euclidean)     1-shot  0.001  62.20        -      1    3073    8       -      -   -
Classical ProtoNet (Euclidean)     1-shot  0.005  61.28        -      1    3073    8       -      -   -
Classical ProtoNet (Euclidean)     1-shot  0.01   61.08        -      1    3073    8       -      -   -
Classical ProtoNet (Euclidean)     5-shot  0.001  73.19        -      1    3073    8       -      -   -
Classical ProtoNet (Euclidean)     5-shot  0.005  73.19        -      1    3073    8       -      -   -
Classical ProtoNet (Euclidean)     5-shot  0.01   73.19        -      1    3073    8       -      -   -
Classical ProtoNet (cosine)        1-shot  0.001  60.36        -      1    3073    8       -      -   -
Classical ProtoNet (cosine)        1-shot  0.005  61.11        -      1    3073    8       -      -   -
Classical ProtoNet (cosine)        1-shot  0.01   61.51        -      1    3073    8       -      -   -
Classical ProtoNet (cosine)        5-shot  0.001  71.06        -      1    3073    8       -      -   -
Classical ProtoNet (cosine)        5-shot  0.005  71.07        -      1    3073    8       -      -   -
Classical ProtoNet (cosine)        5-shot  0.01   71.41        -      1    3073    8       -      -   -
Circuit-bypass control             1-shot  0.001  58.33        -      1    3137    8       -      -   -
Circuit-bypass control             1-shot  0.005  59.25        -      1    3137    8       -      -   -
Circuit-bypass control             1-shot  0.01   62.08        -      1    3137    8       -      -   -
Circuit-bypass control             5-shot  0.001  69.40        -      1    3137    8       -      -   -
Circuit-bypass control             5-shot  0.005  71.23        -      1    3137    8       -      -   -
Circuit-bypass control             5-shot  0.01   71.40        -      1    3137    8       -      -   -
Variant A (measurement space)      1-shot  0.001  56.35        -      1    3121    8       8     15  24
Variant A (measurement space)      1-shot  0.005  52.52        -      1    3121    8       8     15  24
Variant A (measurement space)      1-shot  0.01   46.74        -      1    3121    8       8     15  24
Variant A (measurement space)      5-shot  0.001  67.85        -      1    3121    8       8     15  24
Variant A (measurement space)      5-shot  0.005  63.42        -      1    3121    8       8     15  24
Variant A (measurement space)      5-shot  0.01   58.26        -      1    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         1-shot  0.001  60.48        -      1    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         1-shot  0.005  59.29        -      1    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         1-shot  0.01   53.17        -      1    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         5-shot  0.001  68.34        -      1    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         5-shot  0.005  67.48        -      1    3121    8       8     15  24
QPN-FSTC (Variant B, ours)         5-shot  0.01   66.52        -      1    3121    8       8     15  24
Variant B-Liu (amplitude average)  1-shot  0.001  60.48        -      1    3121    8       8     15  24
Variant B-Liu (amplitude average)  1-shot  0.005  59.29        -      1    3121    8       8     15  24
Variant B-Liu (amplitude average)  1-shot  0.01   53.17        -      1    3121    8       8     15  24
Variant B-Liu (amplitude average)  5-shot  0.001  67.73        -      1    3121    8       8     15  24
Variant B-Liu (amplitude average)  5-shot  0.005  66.26        -      1    3121    8       8     15  24
Variant B-Liu (amplitude average)  5-shot  0.01   63.08        -      1    3121    8       8     15  24
```
