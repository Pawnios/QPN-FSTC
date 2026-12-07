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
