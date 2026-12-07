### Widening the input to 64 features

```
method                             shot    lr     acc %  seed sd  seeds  params  dim  qubits  depth  2q
-------------------------------------------------------------------------------------------------------
Classical ProtoNet (Euclidean)     1-shot  0.005  62.97     1.99     10   24577   64       -      -   -
Classical ProtoNet (Euclidean)     5-shot  0.005  75.20     2.70     10   24577   64       -      -   -
Classical ProtoNet (cosine)        1-shot  0.005  63.17     2.64     10   24577   64       -      -   -
Classical ProtoNet (cosine)        5-shot  0.005  74.01     3.14     10   24577   64       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  0.001  65.04     0.36      5   24705   64       8     40  64
QPN-FSTC (Variant B, ours)         5-shot  0.001  72.99     0.17      5   24705   64       8     40  64
Variant B-Liu (amplitude average)  1-shot  0.001  65.04     0.36      5   24705   64       8     40  64
Variant B-Liu (amplitude average)  5-shot  0.001  72.27     0.25      5   24705   64       8     40  64
```
