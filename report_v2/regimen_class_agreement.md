# Regimen-class vs exact-regimen Top-k (Fed-XGBoost, wide grid)

Class agreement = the class of the regimen actually given appears among the classes of the Top-k candidates. Random reference is exact on the same eligible candidate sets: 1 - C(n-m,k)/C(n,k). Values are patient-cluster means with 95% bootstrap CIs. 'covered' = given regimen in the candidate set (same denominator as the reported exact Top-k); 'itt' = all labelled decision points.

## Scope: covered (n = 4370 decision-point evaluations)

| stage                   |   k | exact [95% CI]       |   exact random |   exact lift | class [95% CI]       |   class random |   class lift |
|:------------------------|----:|:---------------------|---------------:|-------------:|:---------------------|---------------:|-------------:|
| stage2                  |   1 | 0.042 [0.033, 0.051] |          0.024 |         1.76 | 0.418 [0.396, 0.440] |          0.274 |         1.53 |
| stage2                  |   3 | 0.111 [0.098, 0.124] |          0.071 |         1.56 | 0.507 [0.485, 0.530] |          0.556 |         0.91 |
| stage2                  |   5 | 0.185 [0.170, 0.201] |          0.118 |         1.57 | 0.532 [0.511, 0.556] |          0.702 |         0.76 |
| stage3 (threshold 4.94) |   1 | 0.050 [0.040, 0.060] |          0.024 |         2.1  | 0.422 [0.399, 0.447] |          0.274 |         1.54 |
| stage3 (threshold 4.94) |   3 | 0.125 [0.110, 0.140] |          0.071 |         1.77 | 0.531 [0.510, 0.554] |          0.556 |         0.96 |
| stage3 (threshold 4.94) |   5 | 0.205 [0.186, 0.223] |          0.118 |         1.74 | 0.616 [0.595, 0.638] |          0.702 |         0.88 |
| stage3 (threshold 4.00) |   1 | 0.050 [0.040, 0.060] |          0.024 |         2.1  | 0.421 [0.398, 0.446] |          0.274 |         1.54 |
| stage3 (threshold 4.00) |   3 | 0.126 [0.110, 0.140] |          0.071 |         1.78 | 0.531 [0.509, 0.554] |          0.556 |         0.96 |
| stage3 (threshold 4.00) |   5 | 0.205 [0.186, 0.223] |          0.118 |         1.74 | 0.615 [0.594, 0.638] |          0.702 |         0.88 |


## Scope: itt (n = 5985 decision-point evaluations)

| stage                   |   k | exact [95% CI]       |   exact random |   exact lift | class [95% CI]       |   class random |   class lift |
|:------------------------|----:|:---------------------|---------------:|-------------:|:---------------------|---------------:|-------------:|
| stage2                  |   1 | 0.031 [0.024, 0.038] |          0.017 |         1.77 | 0.330 [0.314, 0.348] |          0.256 |         1.29 |
| stage2                  |   3 | 0.081 [0.071, 0.090] |          0.052 |         1.57 | 0.415 [0.397, 0.434] |          0.496 |         0.84 |
| stage2                  |   5 | 0.135 [0.124, 0.147] |          0.086 |         1.57 | 0.437 [0.417, 0.456] |          0.61  |         0.72 |
| stage3 (threshold 4.94) |   1 | 0.036 [0.030, 0.044] |          0.017 |         2.11 | 0.326 [0.308, 0.344] |          0.256 |         1.27 |
| stage3 (threshold 4.94) |   3 | 0.092 [0.082, 0.103] |          0.052 |         1.77 | 0.421 [0.403, 0.441] |          0.496 |         0.85 |
| stage3 (threshold 4.94) |   5 | 0.150 [0.137, 0.164] |          0.086 |         1.74 | 0.492 [0.473, 0.513] |          0.61  |         0.81 |
| stage3 (threshold 4.00) |   1 | 0.036 [0.030, 0.044] |          0.017 |         2.11 | 0.326 [0.307, 0.344] |          0.256 |         1.27 |
| stage3 (threshold 4.00) |   3 | 0.092 [0.082, 0.103] |          0.052 |         1.78 | 0.420 [0.402, 0.441] |          0.496 |         0.85 |
| stage3 (threshold 4.00) |   5 | 0.150 [0.137, 0.164] |          0.086 |         1.74 | 0.492 [0.472, 0.513] |          0.61  |         0.81 |


Stage-3 thresholds: stage3 (threshold 4.94): precision 0.903, recall 0.283; stage3 (threshold 4.00): precision 0.806, recall 0.505
