### Finite measurement shots (hardware-noise check)

```
method                             shot    reduction       measurement shots  acc %  seed sd  seeds  params  dim  qubits  depth  2q
-----------------------------------------------------------------------------------------------------------------------------------
QPN-FSTC (Variant B, ours)         1-shot  Learned linear  100                58.30     0.23      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  Learned linear  1,000              60.69     0.40      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  Learned linear  10,000             60.93     0.37      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  Learned linear  exact              60.93     0.38      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  PCA             100                21.43     0.17      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  PCA             1,000              23.58     0.40      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  PCA             10,000             26.32     0.12      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  PCA             exact              29.04     0.23      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  LDA             100                22.36     0.23      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  LDA             1,000              25.20     0.31      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  LDA             10,000             29.14     0.21      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  LDA             exact              32.90     0.61      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  Learned linear  100                67.16     0.45      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  Learned linear  1,000              68.11     0.50      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  Learned linear  10,000             68.20     0.46      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  Learned linear  exact              68.22     0.45      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  PCA             100                23.46     0.16      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  PCA             1,000              28.79     0.19      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  PCA             10,000             35.74     0.26      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  PCA             exact              40.19     0.17      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  LDA             100                25.62     0.40      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  LDA             1,000              33.83     0.55      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  LDA             10,000             42.23     0.57      5       -    -       -      -   -
QPN-FSTC (Variant B, ours)         5-shot  LDA             exact              46.72     0.46      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  Learned linear  100                53.60     0.59      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  Learned linear  1,000              60.00     0.28      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  Learned linear  10,000             60.82     0.29      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  Learned linear  exact              60.93     0.38      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  PCA             100                22.38     0.21      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  PCA             1,000              26.70     0.39      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  PCA             10,000             28.68     0.26      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  PCA             exact              29.04     0.23      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  LDA             100                23.59     0.39      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  LDA             1,000              29.74     0.55      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  LDA             10,000             32.46     0.59      5       -    -       -      -   -
Variant B-Liu (amplitude average)  1-shot  LDA             exact              32.90     0.61      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  Learned linear  100                64.61     0.49      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  Learned linear  1,000              67.34     0.49      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  Learned linear  10,000             67.61     0.47      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  Learned linear  exact              67.65     0.48      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  PCA             100                23.90     0.26      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  PCA             1,000              30.73     0.18      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  PCA             10,000             34.09     0.25      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  PCA             exact              34.59     0.32      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  LDA             100                26.72     0.34      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  LDA             1,000              37.04     0.68      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  LDA             10,000             40.90     0.59      5       -    -       -      -   -
Variant B-Liu (amplitude average)  5-shot  LDA             exact              41.53     0.49      5       -    -       -      -   -
```
