caffeinate -i bash run_final.sh 2>&1 | tee results/run.log
=== MAIN GRID: 7 methods x {1,5}-shot x seeds [0 1 2], 5000 train episodes ===
  run   nearest_centroid_5way1shot_w8_seed0
nearest_centroid: 0 trainable parameters
TEST nearest_centroid 5-way 1-shot: 64.24 +/- 0.86  (1000 episodes) -> results/nearest_centroid_5way1shot_w8_seed0.json
  run   classical_euclid_5way1shot_w8_seed0
classical_euclid: 3072 trainable parameters
  ep   1000  loss 0.5967  val 0.5624  best 0.5624  1s
  ep   2000  loss 0.2218  val 0.5555  best 0.5624  1s
  ep   3000  loss 0.3361  val 0.5647  best 0.5647  2s
  ep   4000  loss 1.1461  val 0.5551  best 0.5647  2s
  ep   5000  loss 0.7709  val 0.5477  best 0.5647  2s
TEST classical_euclid 5-way 1-shot: 60.97 +/- 0.89  (1000 episodes) -> results/classical_euclid_5way1shot_w8_seed0.json
  run   classical_cosine_5way1shot_w8_seed0
classical_cosine: 3072 trainable parameters
  ep   1000  loss 0.6403  val 0.5279  best 0.5279  1s
  ep   2000  loss 0.1641  val 0.5289  best 0.5289  1s
  ep   3000  loss 0.4429  val 0.5395  best 0.5395  1s
  ep   4000  loss 1.0240  val 0.5439  best 0.5439  2s
  ep   5000  loss 0.9062  val 0.5320  best 0.5439  2s
TEST classical_cosine 5-way 1-shot: 59.46 +/- 0.89  (1000 episodes) -> results/classical_cosine_5way1shot_w8_seed0.json
  run   bypass_5way1shot_w8_seed0
bypass: 3136 trainable parameters
  ep   1000  loss 0.7274  val 0.5247  best 0.5247  1s
  ep   2000  loss 0.2662  val 0.5129  best 0.5247  1s
  ep   3000  loss 0.4300  val 0.5516  best 0.5516  1s
  ep   4000  loss 1.1472  val 0.5391  best 0.5516  2s
  ep   5000  loss 0.7377  val 0.5419  best 0.5516  2s
TEST bypass 5-way 1-shot: 58.84 +/- 0.89  (1000 episodes) -> results/bypass_5way1shot_w8_seed0.json
  run   classical_euclid_5way1shot_w64_seed0
classical_euclid: 24576 trainable parameters
  ep   1000  loss 0.5294  val 0.5521  best 0.5521  1s
  ep   2000  loss 0.1899  val 0.5533  best 0.5533  1s
  ep   3000  loss 0.5044  val 0.5695  best 0.5695  2s
  ep   4000  loss 1.2077  val 0.5651  best 0.5695  2s
  ep   5000  loss 0.6559  val 0.5543  best 0.5695  3s
TEST classical_euclid 5-way 1-shot: 63.25 +/- 0.88  (1000 episodes) -> results/classical_euclid_5way1shot_w64_seed0.json
  run   classical_cosine_5way1shot_w64_seed0
classical_cosine: 24576 trainable parameters
  ep   1000  loss 0.4929  val 0.5833  best 0.5833  1s
  ep   2000  loss 0.1110  val 0.5703  best 0.5833  1s
  ep   3000  loss 0.4026  val 0.5832  best 0.5833  2s
  ep   4000  loss 1.1898  val 0.5749  best 0.5833  2s
  ep   5000  loss 0.6951  val 0.5805  best 0.5833  3s
TEST classical_cosine 5-way 1-shot: 64.56 +/- 0.88  (1000 episodes) -> results/classical_cosine_5way1shot_w64_seed0.json
  run   variant_a_5way1shot_w8_seed0
circuit: 8 qubits, 96 gates, depth 15
variant_a: 3120 trainable parameters
  ep   1000  loss 0.8088  val 0.4316  best 0.4316  23s
  ep   2000  loss 0.6048  val 0.4295  best 0.4316  44s
  ep   3000  loss 0.8425  val 0.4713  best 0.4713  66s
  ep   4000  loss 1.4180  val 0.4749  best 0.4749  88s
  ep   5000  loss 0.9784  val 0.4561  best 0.4749  111s
TEST variant_a 5-way 1-shot: 54.83 +/- 0.95  (1000 episodes) -> results/variant_a_5way1shot_w8_seed0.json
  run   variant_b_5way1shot_w8_seed0
circuit: 8 qubits, 96 gates, depth 15
variant_b: 3121 trainable parameters
  ep   1000  loss 0.5707  val 0.5192  best 0.5192  22s
  ep   2000  loss 0.5740  val 0.5141  best 0.5192  42s
  ep   3000  loss 0.6339  val 0.5272  best 0.5272  63s
  ep   4000  loss 1.2771  val 0.5352  best 0.5352  86s
  ep   5000  loss 0.8843  val 0.5203  best 0.5352  109s
TEST variant_b 5-way 1-shot: 59.29 +/- 0.87  (1000 episodes) -> results/variant_b_5way1shot_w8_seed0.json
  run   variant_b_liu_5way1shot_w8_seed0
circuit: 8 qubits, 96 gates, depth 15
variant_b_liu: 3121 trainable parameters
  ep   1000  loss 0.5707  val 0.5192  best 0.5192  21s
  ep   2000  loss 0.5740  val 0.5141  best 0.5192  42s
  ep   3000  loss 0.6339  val 0.5272  best 0.5272  63s
  ep   4000  loss 1.2771  val 0.5352  best 0.5352  84s
  ep   5000  loss 0.8843  val 0.5203  best 0.5352  105s
TEST variant_b_liu 5-way 1-shot: 59.29 +/- 0.87  (1000 episodes) -> results/variant_b_liu_5way1shot_w8_seed0.json
  run   nearest_centroid_5way5shot_w8_seed0
nearest_centroid: 0 trainable parameters
TEST nearest_centroid 5-way 5-shot: 80.07 +/- 0.75  (1000 episodes) -> results/nearest_centroid_5way5shot_w8_seed0.json
  run   classical_euclid_5way5shot_w8_seed0
classical_euclid: 3072 trainable parameters
  ep   1000  loss 0.4547  val 0.7209  best 0.7209  1s
  ep   2000  loss 0.3436  val 0.7248  best 0.7248  1s
  ep   3000  loss 0.6604  val 0.7151  best 0.7248  2s
  ep   4000  loss 0.7453  val 0.7148  best 0.7248  2s
  ep   5000  loss 0.6236  val 0.7107  best 0.7248  2s
TEST classical_euclid 5-way 5-shot: 73.50 +/- 0.76  (1000 episodes) -> results/classical_euclid_5way5shot_w8_seed0.json
  run   classical_cosine_5way5shot_w8_seed0
classical_cosine: 3072 trainable parameters
  ep   1000  loss 0.6267  val 0.6927  best 0.6927  1s
  ep   2000  loss 0.4185  val 0.6971  best 0.6971  1s
  ep   3000  loss 0.7490  val 0.6781  best 0.6971  2s
  ep   4000  loss 0.7364  val 0.6824  best 0.6971  2s
  ep   5000  loss 0.6038  val 0.6905  best 0.6971  2s
TEST classical_cosine 5-way 5-shot: 71.04 +/- 0.76  (1000 episodes) -> results/classical_cosine_5way5shot_w8_seed0.json
  run   bypass_5way5shot_w8_seed0
bypass: 3136 trainable parameters
  ep   1000  loss 0.6087  val 0.6623  best 0.6623  1s
  ep   2000  loss 0.3966  val 0.6732  best 0.6732  1s
  ep   3000  loss 0.8010  val 0.6615  best 0.6732  2s
  ep   4000  loss 0.7585  val 0.6780  best 0.6780  2s
  ep   5000  loss 0.5766  val 0.6839  best 0.6839  2s
TEST bypass 5-way 5-shot: 71.24 +/- 0.75  (1000 episodes) -> results/bypass_5way5shot_w8_seed0.json
  run   classical_euclid_5way5shot_w64_seed0
classical_euclid: 24576 trainable parameters
  ep   1000  loss 0.3216  val 0.7460  best 0.7460  1s
  ep   2000  loss 0.4351  val 0.7363  best 0.7460  1s
  ep   3000  loss 0.5726  val 0.7508  best 0.7508  2s
  ep   4000  loss 0.5825  val 0.7437  best 0.7508  2s
  ep   5000  loss 0.6365  val 0.7375  best 0.7508  2s
TEST classical_euclid 5-way 5-shot: 76.60 +/- 0.74  (1000 episodes) -> results/classical_euclid_5way5shot_w64_seed0.json
  run   classical_cosine_5way5shot_w64_seed0
classical_cosine: 24576 trainable parameters
  ep   1000  loss 0.3464  val 0.7397  best 0.7397  1s
  ep   2000  loss 0.3642  val 0.7441  best 0.7441  1s
  ep   3000  loss 0.5566  val 0.7427  best 0.7441  2s
  ep   4000  loss 0.7105  val 0.7489  best 0.7489  2s
  ep   5000  loss 0.5380  val 0.7459  best 0.7489  3s
TEST classical_cosine 5-way 5-shot: 76.10 +/- 0.73  (1000 episodes) -> results/classical_cosine_5way5shot_w64_seed0.json
  run   variant_a_5way5shot_w8_seed0
circuit: 8 qubits, 96 gates, depth 15
variant_a: 3120 trainable parameters
  ep   1000  loss 1.0663  val 0.5840  best 0.5840  28s
  ep   2000  loss 0.5522  val 0.5881  best 0.5881  56s
  ep   3000  loss 1.0384  val 0.5712  best 0.5881  84s
  ep   4000  loss 0.9951  val 0.5744  best 0.5881  111s
  ep   5000  loss 0.9297  val 0.5664  best 0.5881  138s
TEST variant_a 5-way 5-shot: 62.04 +/- 0.79  (1000 episodes) -> results/variant_a_5way5shot_w8_seed0.json
  run   variant_b_5way5shot_w8_seed0
circuit: 8 qubits, 96 gates, depth 15
variant_b: 3121 trainable parameters
  ep   1000  loss 0.4737  val 0.6797  best 0.6797  29s
  ep   2000  loss 0.4293  val 0.6641  best 0.6797  57s
  ep   3000  loss 0.8844  val 0.6665  best 0.6797  86s
  ep   4000  loss 1.0254  val 0.6385  best 0.6797  115s
  ep   5000  loss 0.8114  val 0.6545  best 0.6797  150s
TEST variant_b 5-way 5-shot: 67.48 +/- 0.75  (1000 episodes) -> results/variant_b_5way5shot_w8_seed0.json
  run   variant_b_liu_5way5shot_w8_seed0
circuit: 8 qubits, 96 gates, depth 15
variant_b_liu: 3121 trainable parameters
  ep   1000  loss 0.4782  val 0.6709  best 0.6709  28s
  ep   2000  loss 0.4405  val 0.6549  best 0.6709  55s
  ep   3000  loss 0.7222  val 0.6463  best 0.6709  83s
  ep   4000  loss 1.2026  val 0.6185  best 0.6709  109s
  ep   5000  loss 0.9018  val 0.6493  best 0.6709  136s
TEST variant_b_liu 5-way 5-shot: 66.26 +/- 0.77  (1000 episodes) -> results/variant_b_liu_5way5shot_w8_seed0.json
  run   nearest_centroid_5way1shot_w8_seed1
nearest_centroid: 0 trainable parameters
TEST nearest_centroid 5-way 1-shot: 64.24 +/- 0.86  (1000 episodes) -> results/nearest_centroid_5way1shot_w8_seed1.json
  run   classical_euclid_5way1shot_w8_seed1
classical_euclid: 3072 trainable parameters
  ep   1000  loss 1.5101  val 0.5345  best 0.5345  1s
  ep   2000  loss 0.7774  val 0.5453  best 0.5453  1s
  ep   3000  loss 0.5742  val 0.5471  best 0.5471  2s
  ep   4000  loss 0.6532  val 0.5613  best 0.5613  2s
  ep   5000  loss 0.6578  val 0.5583  best 0.5613  2s
TEST classical_euclid 5-way 1-shot: 60.69 +/- 0.87  (1000 episodes) -> results/classical_euclid_5way1shot_w8_seed1.json
  run   classical_cosine_5way1shot_w8_seed1
classical_cosine: 3072 trainable parameters
  ep   1000  loss 1.6714  val 0.5351  best 0.5351  1s
  ep   2000  loss 0.8373  val 0.5411  best 0.5411  1s
  ep   3000  loss 0.6989  val 0.5513  best 0.5513  1s
  ep   4000  loss 0.6015  val 0.5509  best 0.5513  2s
  ep   5000  loss 0.6928  val 0.5416  best 0.5513  2s
TEST classical_cosine 5-way 1-shot: 59.89 +/- 0.88  (1000 episodes) -> results/classical_cosine_5way1shot_w8_seed1.json
  run   bypass_5way1shot_w8_seed1
bypass: 3136 trainable parameters
  ep   1000  loss 1.3894  val 0.5137  best 0.5137  1s
  ep   2000  loss 0.7442  val 0.5252  best 0.5252  1s
  ep   3000  loss 0.6932  val 0.5437  best 0.5437  1s
  ep   4000  loss 0.5679  val 0.5416  best 0.5437  2s
  ep   5000  loss 0.6601  val 0.5281  best 0.5437  2s
TEST bypass 5-way 1-shot: 60.03 +/- 0.88  (1000 episodes) -> results/bypass_5way1shot_w8_seed1.json
  run   classical_euclid_5way1shot_w64_seed1
classical_euclid: 24576 trainable parameters
  ep   1000  loss 1.3611  val 0.5291  best 0.5291  1s
  ep   2000  loss 0.7152  val 0.5435  best 0.5435  1s
  ep   3000  loss 0.4069  val 0.5552  best 0.5552  2s
  ep   4000  loss 0.6776  val 0.5692  best 0.5692  2s
  ep   5000  loss 0.6343  val 0.5553  best 0.5692  2s
TEST classical_euclid 5-way 1-shot: 63.02 +/- 0.86  (1000 episodes) -> results/classical_euclid_5way1shot_w64_seed1.json
  run   classical_cosine_5way1shot_w64_seed1
classical_cosine: 24576 trainable parameters
  ep   1000  loss 1.7893  val 0.5625  best 0.5625  1s
  ep   2000  loss 0.6765  val 0.5764  best 0.5764  1s
  ep   3000  loss 0.5187  val 0.5780  best 0.5780  2s
  ep   4000  loss 0.6094  val 0.5860  best 0.5860  2s
  ep   5000  loss 0.6034  val 0.5728  best 0.5860  3s
TEST classical_cosine 5-way 1-shot: 64.32 +/- 0.89  (1000 episodes) -> results/classical_cosine_5way1shot_w64_seed1.json
  run   variant_a_5way1shot_w8_seed1
circuit: 8 qubits, 96 gates, depth 15
variant_a: 3120 trainable parameters
  ep   1000  loss 1.2674  val 0.4011  best 0.4011  22s
  ep   2000  loss 1.1036  val 0.3940  best 0.4011  45s
  ep   3000  loss 0.9836  val 0.4369  best 0.4369  68s
  ep   4000  loss 0.7426  val 0.4249  best 0.4369  90s
  ep   5000  loss 0.8297  val 0.4033  best 0.4369  112s
TEST variant_a 5-way 1-shot: 46.68 +/- 0.87  (1000 episodes) -> results/variant_a_5way1shot_w8_seed1.json
  run   variant_b_5way1shot_w8_seed1
circuit: 8 qubits, 96 gates, depth 15
variant_b: 3121 trainable parameters
  ep   1000  loss 1.1702  val 0.5368  best 0.5368  22s
  ep   2000  loss 0.7730  val 0.5071  best 0.5368  43s
  ep   3000  loss 0.7111  val 0.5285  best 0.5368  64s
  ep   4000  loss 0.9625  val 0.5387  best 0.5387  86s
  ep   5000  loss 0.9480  val 0.5333  best 0.5387  107s
TEST variant_b 5-way 1-shot: 56.99 +/- 0.87  (1000 episodes) -> results/variant_b_5way1shot_w8_seed1.json
  run   variant_b_liu_5way1shot_w8_seed1
circuit: 8 qubits, 96 gates, depth 15
variant_b_liu: 3121 trainable parameters
  ep   1000  loss 1.1702  val 0.5368  best 0.5368  20s
  ep   2000  loss 0.7730  val 0.5071  best 0.5368  41s
  ep   3000  loss 0.7111  val 0.5285  best 0.5368  61s
  ep   4000  loss 0.9625  val 0.5387  best 0.5387  81s
  ep   5000  loss 0.9480  val 0.5333  best 0.5387  100s
TEST variant_b_liu 5-way 1-shot: 56.99 +/- 0.87  (1000 episodes) -> results/variant_b_liu_5way1shot_w8_seed1.json
  run   nearest_centroid_5way5shot_w8_seed1
nearest_centroid: 0 trainable parameters
TEST nearest_centroid 5-way 5-shot: 80.07 +/- 0.75  (1000 episodes) -> results/nearest_centroid_5way5shot_w8_seed1.json
  run   classical_euclid_5way5shot_w8_seed1
classical_euclid: 3072 trainable parameters
  ep   1000  loss 0.6451  val 0.7233  best 0.7233  1s
  ep   2000  loss 0.4301  val 0.7185  best 0.7233  1s
  ep   3000  loss 0.4713  val 0.7059  best 0.7233  2s
  ep   4000  loss 0.4027  val 0.7121  best 0.7233  2s
  ep   5000  loss 0.9284  val 0.7076  best 0.7233  2s
TEST classical_euclid 5-way 5-shot: 72.15 +/- 0.75  (1000 episodes) -> results/classical_euclid_5way5shot_w8_seed1.json
  run   classical_cosine_5way5shot_w8_seed1
classical_cosine: 3072 trainable parameters
  ep   1000  loss 0.5980  val 0.6813  best 0.6813  1s
  ep   2000  loss 0.6095  val 0.6935  best 0.6935  1s
  ep   3000  loss 0.4473  val 0.6735  best 0.6935  2s
  ep   4000  loss 0.3317  val 0.6800  best 0.6935  2s
  ep   5000  loss 0.8077  val 0.6883  best 0.6935  2s
TEST classical_cosine 5-way 5-shot: 71.10 +/- 0.76  (1000 episodes) -> results/classical_cosine_5way5shot_w8_seed1.json
  run   bypass_5way5shot_w8_seed1
bypass: 3136 trainable parameters
  ep   1000  loss 0.7674  val 0.6771  best 0.6771  1s
  ep   2000  loss 0.4546  val 0.6856  best 0.6856  1s
  ep   3000  loss 0.4320  val 0.6839  best 0.6856  1s
  ep   4000  loss 0.4583  val 0.6760  best 0.6856  2s
  ep   5000  loss 0.8037  val 0.6737  best 0.6856  2s
TEST bypass 5-way 5-shot: 71.81 +/- 0.76  (1000 episodes) -> results/bypass_5way5shot_w8_seed1.json
  run   classical_euclid_5way5shot_w64_seed1
classical_euclid: 24576 trainable parameters
  ep   1000  loss 0.3533  val 0.7380  best 0.7380  1s
  ep   2000  loss 0.5652  val 0.7375  best 0.7380  1s
  ep   3000  loss 0.4265  val 0.7407  best 0.7407  2s
  ep   4000  loss 0.1353  val 0.7343  best 0.7407  2s
  ep   5000  loss 0.8529  val 0.7481  best 0.7481  3s
TEST classical_euclid 5-way 5-shot: 77.53 +/- 0.75  (1000 episodes) -> results/classical_euclid_5way5shot_w64_seed1.json
  run   classical_cosine_5way5shot_w64_seed1
classical_cosine: 24576 trainable parameters
  ep   1000  loss 0.4231  val 0.7384  best 0.7384  1s
  ep   2000  loss 0.5809  val 0.7467  best 0.7467  1s
  ep   3000  loss 0.4284  val 0.7432  best 0.7467  2s
  ep   4000  loss 0.1835  val 0.7388  best 0.7467  2s
  ep   5000  loss 0.8458  val 0.7544  best 0.7544  3s
TEST classical_cosine 5-way 5-shot: 76.94 +/- 0.73  (1000 episodes) -> results/classical_cosine_5way5shot_w64_seed1.json
  run   variant_a_5way5shot_w8_seed1
circuit: 8 qubits, 96 gates, depth 15
variant_a: 3120 trainable parameters
  ep   1000  loss 1.1428  val 0.5632  best 0.5632  28s
  ep   2000  loss 1.0844  val 0.5736  best 0.5736  57s
  ep   3000  loss 0.9011  val 0.5644  best 0.5736  86s
  ep   4000  loss 0.7168  val 0.5675  best 0.5736  114s
  ep   5000  loss 1.0947  val 0.5592  best 0.5736  142s
TEST variant_a 5-way 5-shot: 62.88 +/- 0.82  (1000 episodes) -> results/variant_a_5way5shot_w8_seed1.json
  run   variant_b_5way5shot_w8_seed1
circuit: 8 qubits, 96 gates, depth 15
variant_b: 3121 trainable parameters
  ep   1000  loss 0.7125  val 0.6673  best 0.6673  27s
  ep   2000  loss 0.6160  val 0.6627  best 0.6673  55s
  ep   3000  loss 0.5542  val 0.6676  best 0.6676  82s
  ep   4000  loss 0.6707  val 0.6540  best 0.6676  109s
  ep   5000  loss 1.0335  val 0.6651  best 0.6676  136s
TEST variant_b 5-way 5-shot: 69.81 +/- 0.72  (1000 episodes) -> results/variant_b_5way5shot_w8_seed1.json
  run   variant_b_liu_5way5shot_w8_seed1
circuit: 8 qubits, 96 gates, depth 15
variant_b_liu: 3121 trainable parameters
  ep   1000  loss 0.6861  val 0.6512  best 0.6512  26s
  ep   2000  loss 0.6967  val 0.6461  best 0.6512  51s
  ep   3000  loss 0.5205  val 0.6423  best 0.6512  75s
  ep   4000  loss 0.7318  val 0.6501  best 0.6512  100s
  ep   5000  loss 1.0245  val 0.6252  best 0.6512  125s
TEST variant_b_liu 5-way 5-shot: 67.16 +/- 0.77  (1000 episodes) -> results/variant_b_liu_5way5shot_w8_seed1.json
  run   nearest_centroid_5way1shot_w8_seed2
nearest_centroid: 0 trainable parameters
TEST nearest_centroid 5-way 1-shot: 64.24 +/- 0.86  (1000 episodes) -> results/nearest_centroid_5way1shot_w8_seed2.json
  run   classical_euclid_5way1shot_w8_seed2
classical_euclid: 3072 trainable parameters
  ep   1000  loss 0.8878  val 0.5505  best 0.5505  1s
  ep   2000  loss 1.6801  val 0.5677  best 0.5677  1s
  ep   3000  loss 0.5046  val 0.5540  best 0.5677  2s
  ep   4000  loss 0.9309  val 0.5533  best 0.5677  2s
  ep   5000  loss 0.5296  val 0.5565  best 0.5677  2s
TEST classical_euclid 5-way 1-shot: 61.12 +/- 0.88  (1000 episodes) -> results/classical_euclid_5way1shot_w8_seed2.json
  run   classical_cosine_5way1shot_w8_seed2
classical_cosine: 3072 trainable parameters
  ep   1000  loss 0.9727  val 0.5329  best 0.5329  1s
  ep   2000  loss 1.7884  val 0.5517  best 0.5517  1s
  ep   3000  loss 0.4958  val 0.5539  best 0.5539  2s
  ep   4000  loss 0.8728  val 0.5495  best 0.5539  2s
  ep   5000  loss 0.6734  val 0.5519  best 0.5539  2s
TEST classical_cosine 5-way 1-shot: 59.54 +/- 0.91  (1000 episodes) -> results/classical_cosine_5way1shot_w8_seed2.json
  run   bypass_5way1shot_w8_seed2
bypass: 3136 trainable parameters
  ep   1000  loss 0.8982  val 0.5183  best 0.5183  1s
  ep   2000  loss 1.6756  val 0.5455  best 0.5455  1s
  ep   3000  loss 0.5699  val 0.5505  best 0.5505  2s
  ep   4000  loss 0.8464  val 0.5336  best 0.5505  2s
  ep   5000  loss 0.6653  val 0.5392  best 0.5505  2s
TEST bypass 5-way 1-shot: 59.90 +/- 0.89  (1000 episodes) -> results/bypass_5way1shot_w8_seed2.json
  run   classical_euclid_5way1shot_w64_seed2
classical_euclid: 24576 trainable parameters
  ep   1000  loss 0.9098  val 0.5369  best 0.5369  1s
  ep   2000  loss 1.5282  val 0.5520  best 0.5520  1s
  ep   3000  loss 0.4176  val 0.5448  best 0.5520  2s
  ep   4000  loss 0.6836  val 0.5697  best 0.5697  2s
  ep   5000  loss 0.3832  val 0.5513  best 0.5697  2s
TEST classical_euclid 5-way 1-shot: 62.65 +/- 0.85  (1000 episodes) -> results/classical_euclid_5way1shot_w64_seed2.json
  run   classical_cosine_5way1shot_w64_seed2
classical_cosine: 24576 trainable parameters
  ep   1000  loss 0.8593  val 0.5537  best 0.5537  1s
  ep   2000  loss 1.7420  val 0.5808  best 0.5808  1s
  ep   3000  loss 0.4402  val 0.5752  best 0.5808  2s
  ep   4000  loss 0.6665  val 0.5887  best 0.5887  2s
  ep   5000  loss 0.4878  val 0.5876  best 0.5887  3s
TEST classical_cosine 5-way 1-shot: 64.82 +/- 0.89  (1000 episodes) -> results/classical_cosine_5way1shot_w64_seed2.json
  run   variant_a_5way1shot_w8_seed2
circuit: 8 qubits, 96 gates, depth 15
variant_a: 3120 trainable parameters
  ep   1000  loss 1.0535  val 0.4661  best 0.4661  25s
  ep   2000  loss 1.5542  val 0.4659  best 0.4661  50s
  ep   3000  loss 0.8631  val 0.4416  best 0.4661  73s
  ep   4000  loss 1.1809  val 0.4535  best 0.4661  99s
  ep   5000  loss 0.9675  val 0.4500  best 0.4661  134s
TEST variant_a 5-way 1-shot: 51.89 +/- 0.89  (1000 episodes) -> results/variant_a_5way1shot_w8_seed2.json
  run   variant_b_5way1shot_w8_seed2
circuit: 8 qubits, 96 gates, depth 15
variant_b: 3121 trainable parameters
  ep   1000  loss 0.9202  val 0.5351  best 0.5351  21s
  ep   2000  loss 1.8125  val 0.5541  best 0.5541  41s
  ep   3000  loss 0.5964  val 0.5187  best 0.5541  61s
  ep   4000  loss 1.0600  val 0.5312  best 0.5541  82s
  ep   5000  loss 0.9026  val 0.5369  best 0.5541  102s
TEST variant_b 5-way 1-shot: 59.77 +/- 0.88  (1000 episodes) -> results/variant_b_5way1shot_w8_seed2.json
  run   variant_b_liu_5way1shot_w8_seed2
circuit: 8 qubits, 96 gates, depth 15
variant_b_liu: 3121 trainable parameters
  ep   1000  loss 0.9202  val 0.5351  best 0.5351  21s
  ep   2000  loss 1.8125  val 0.5541  best 0.5541  41s
  ep   3000  loss 0.5964  val 0.5187  best 0.5541  61s
  ep   4000  loss 1.0600  val 0.5312  best 0.5541  80s
  ep   5000  loss 0.9026  val 0.5369  best 0.5541  100s
TEST variant_b_liu 5-way 1-shot: 59.77 +/- 0.88  (1000 episodes) -> results/variant_b_liu_5way1shot_w8_seed2.json
  run   nearest_centroid_5way5shot_w8_seed2
nearest_centroid: 0 trainable parameters
TEST nearest_centroid 5-way 5-shot: 80.07 +/- 0.75  (1000 episodes) -> results/nearest_centroid_5way5shot_w8_seed2.json
  run   classical_euclid_5way5shot_w8_seed2
classical_euclid: 3072 trainable parameters
  ep   1000  loss 0.8558  val 0.7237  best 0.7237  1s
  ep   2000  loss 0.2752  val 0.7187  best 0.7237  1s
  ep   3000  loss 0.3611  val 0.7132  best 0.7237  2s
  ep   4000  loss 0.5874  val 0.7032  best 0.7237  2s
  ep   5000  loss 0.3189  val 0.7129  best 0.7237  2s
TEST classical_euclid 5-way 5-shot: 73.16 +/- 0.75  (1000 episodes) -> results/classical_euclid_5way5shot_w8_seed2.json
  run   classical_cosine_5way5shot_w8_seed2
classical_cosine: 3072 trainable parameters
  ep   1000  loss 0.7267  val 0.6763  best 0.6763  1s
  ep   2000  loss 0.3427  val 0.6821  best 0.6821  1s
  ep   3000  loss 0.3887  val 0.6736  best 0.6821  2s
  ep   4000  loss 0.7928  val 0.6789  best 0.6821  2s
  ep   5000  loss 0.3544  val 0.6824  best 0.6824  2s
TEST classical_cosine 5-way 5-shot: 70.59 +/- 0.75  (1000 episodes) -> results/classical_cosine_5way5shot_w8_seed2.json
  run   bypass_5way5shot_w8_seed2
bypass: 3136 trainable parameters
  ep   1000  loss 1.0708  val 0.6500  best 0.6500  1s
  ep   2000  loss 0.2761  val 0.6916  best 0.6916  1s
  ep   3000  loss 0.2975  val 0.6769  best 0.6916  1s
  ep   4000  loss 0.5868  val 0.6940  best 0.6940  2s
  ep   5000  loss 0.2844  val 0.6967  best 0.6967  2s
TEST bypass 5-way 5-shot: 71.07 +/- 0.75  (1000 episodes) -> results/bypass_5way5shot_w8_seed2.json
  run   classical_euclid_5way5shot_w64_seed2
classical_euclid: 24576 trainable parameters
  ep   1000  loss 0.7533  val 0.7359  best 0.7359  1s
  ep   2000  loss 0.2393  val 0.7436  best 0.7436  1s
  ep   3000  loss 0.2268  val 0.7519  best 0.7519  2s
  ep   4000  loss 0.6705  val 0.7480  best 0.7519  2s
  ep   5000  loss 0.1972  val 0.7537  best 0.7537  2s
TEST classical_euclid 5-way 5-shot: 76.49 +/- 0.74  (1000 episodes) -> results/classical_euclid_5way5shot_w64_seed2.json
  run   classical_cosine_5way5shot_w64_seed2
classical_cosine: 24576 trainable parameters
  ep   1000  loss 0.7044  val 0.7352  best 0.7352  1s
  ep   2000  loss 0.3430  val 0.7437  best 0.7437  1s
  ep   3000  loss 0.3250  val 0.7399  best 0.7437  2s
  ep   4000  loss 0.7652  val 0.7441  best 0.7441  2s
  ep   5000  loss 0.2525  val 0.7607  best 0.7607  3s
TEST classical_cosine 5-way 5-shot: 76.22 +/- 0.75  (1000 episodes) -> results/classical_cosine_5way5shot_w64_seed2.json
  run   variant_a_5way5shot_w8_seed2
circuit: 8 qubits, 96 gates, depth 15
variant_a: 3120 trainable parameters
  ep   1000  loss 1.1030  val 0.5389  best 0.5389  28s
  ep   2000  loss 0.6310  val 0.5623  best 0.5623  57s
  ep   3000  loss 0.8088  val 0.5621  best 0.5623  86s
  ep   4000  loss 0.8693  val 0.5539  best 0.5623  115s
  ep   5000  loss 1.0294  val 0.5589  best 0.5623  146s
TEST variant_a 5-way 5-shot: 62.74 +/- 0.78  (1000 episodes) -> results/variant_a_5way5shot_w8_seed2.json
  run   variant_b_5way5shot_w8_seed2
circuit: 8 qubits, 96 gates, depth 15
variant_b: 3121 trainable parameters
  ep   1000  loss 1.0779  val 0.6460  best 0.6460  28s
  ep   2000  loss 0.4559  val 0.6536  best 0.6536  54s
  ep   3000  loss 0.4453  val 0.6511  best 0.6536  86s
  ep   4000  loss 0.8396  val 0.6528  best 0.6536  121s
  ep   5000  loss 0.4353  val 0.6611  best 0.6611  156s
TEST variant_b 5-way 5-shot: 66.78 +/- 0.77  (1000 episodes) -> results/variant_b_5way5shot_w8_seed2.json
  run   variant_b_liu_5way5shot_w8_seed2
circuit: 8 qubits, 96 gates, depth 15
variant_b_liu: 3121 trainable parameters
  ep   1000  loss 1.0392  val 0.6348  best 0.6348  28s
  ep   2000  loss 0.5464  val 0.6404  best 0.6404  55s
  ep   3000  loss 0.4152  val 0.6440  best 0.6440  83s
  ep   4000  loss 0.8468  val 0.6435  best 0.6440  110s
  ep   5000  loss 0.4560  val 0.6485  best 0.6485  138s
TEST variant_b_liu 5-way 5-shot: 64.96 +/- 0.74  (1000 episodes) -> results/variant_b_liu_5way5shot_w8_seed2.json

=== RESULTS ===

method                             shot           acc %  seed sd   params   dim  qubits  depth   2q
---------------------------------------------------------------------------------------------------
Nearest centroid (no training)        1     64.24 +/- 0.50     0.00        0     8       -      -    -
Classical ProtoNet (Euclidean)        1     60.93 +/- 0.51     0.22     3072     8       -      -    -
Classical ProtoNet (Euclidean)        1     62.97 +/- 0.50     0.30    24576    64       -      -    -
Classical ProtoNet (cosine)           1     59.63 +/- 0.52     0.23     3072     8       -      -    -
Classical ProtoNet (cosine)           1     64.57 +/- 0.51     0.25    24576    64       -      -    -
Circuit-bypass control                1     59.59 +/- 0.51     0.65     3136     8       -      -    -
Variant A (measurement space)         1     51.13 +/- 0.54     4.13     3120     8       8     15   24
Variant B (density matrix)            1     58.68 +/- 0.51     1.49     3121     8       8     15   24
Variant B-Liu (amplitude average)     1     58.68 +/- 0.51     1.49     3121     8       8     15   24
Nearest centroid (no training)        5     80.07 +/- 0.43     0.00        0     8       -      -    -
Classical ProtoNet (Euclidean)        5     72.94 +/- 0.43     0.70     3072     8       -      -    -
Classical ProtoNet (Euclidean)        5     76.87 +/- 0.43     0.57    24576    64       -      -    -
Classical ProtoNet (cosine)           5     70.91 +/- 0.44     0.28     3072     8       -      -    -
Classical ProtoNet (cosine)           5     76.42 +/- 0.43     0.45    24576    64       -      -    -
Circuit-bypass control                5     71.37 +/- 0.43     0.39     3136     8       -      -    -
Variant A (measurement space)         5     62.55 +/- 0.46     0.45     3120     8       8     15   24
Variant B (density matrix)            5     68.02 +/- 0.43     1.59     3121     8       8     15   24
Variant B-Liu (amplitude average)     5     66.13 +/- 0.44     1.11     3121     8       8     15   24

wrote paper/main_results.csv and paper/main_table.tex
wrote: ['fig_gradnorms.pdf', 'fig_main.pdf', 'fig_paired.pdf']

Table also written to paper/main_table.tex (booktabs, ready to paste).