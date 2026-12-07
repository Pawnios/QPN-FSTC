### QPN-FSTC vs B-Liu (and classical, bypass) across qubit counts

```
method                             shot    lr     acc %  seed sd  seeds  params  dim  qubits  depth  2q
-------------------------------------------------------------------------------------------------------
Classical ProtoNet (Euclidean)     1-shot  0.005  56.83     6.31     20    3841   10       -      -   -
Classical ProtoNet (Euclidean)     5-shot  0.005  67.46     7.42     20    3841   10       -      -   -
Circuit-bypass control             1-shot  0.01   56.16     5.62     20    3941   10       -      -   -
Circuit-bypass control             5-shot  0.01   65.75     7.34     20    3941   10       -      -   -
QPN-FSTC (Variant B, ours)         1-shot  0.001  56.92     5.87     20    3901   10      10     15  30
QPN-FSTC (Variant B, ours)         5-shot  0.001  64.18     5.87     20    3901   10      10     15  30
Variant B-Liu (amplitude average)  1-shot  0.001  56.92     5.87     20    3901   10      10     15  30
Variant B-Liu (amplitude average)  5-shot  0.001  63.51     5.96     20    3901   10      10     15  30
```
