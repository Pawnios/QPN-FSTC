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
