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
