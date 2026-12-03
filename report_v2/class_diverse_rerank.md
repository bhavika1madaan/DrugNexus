# Class-diverse re-ranking (Fed-XGBoost wide grid; scores reused, nothing retrained)

Cells: patient-cluster mean [95% bootstrap CI] (lift over the exact random reference on the same candidate sets). Scope: given regimen in the candidate set.

| stage                   | variant             |   k | class                                                        | exact                                                        |
|:------------------------|:--------------------|----:|:-------------------------------------------------------------|:-------------------------------------------------------------|
| stage2                  | baseline order      |   1 | 0.418 [0.396, 0.440] (1.53x)                                 | 0.042 [0.033, 0.051] (1.76x)                                 |
| stage2                  | baseline order      |   3 | 0.507 [0.485, 0.530] (0.91x)                                 | 0.111 [0.098, 0.124] (1.56x)                                 |
| stage2                  | baseline order      |   5 | 0.532 [0.511, 0.556] (0.76x)                                 | 0.185 [0.170, 0.201] (1.57x)                                 |
| stage2                  | class-diverse cap=1 |   1 | 0.418 [0.396, 0.440] (1.53x; vs diverse-random 0.271: 1.54x) | 0.042 [0.033, 0.051] (1.76x; vs diverse-random 0.024: 1.75x) |
| stage2                  | class-diverse cap=1 |   3 | 0.831 [0.815, 0.847] (1.50x; vs diverse-random 0.874: 0.95x) | 0.107 [0.094, 0.121] (1.51x; vs diverse-random 0.105: 1.02x) |
| stage2                  | class-diverse cap=1 |   5 | 0.979 [0.973, 0.985] (1.39x; vs diverse-random 0.987: 0.99x) | 0.183 [0.167, 0.200] (1.55x; vs diverse-random 0.159: 1.15x) |
| stage2                  | class-diverse cap=2 |   1 | 0.418 [0.396, 0.440] (1.53x; vs diverse-random 0.273: 1.53x) | 0.042 [0.033, 0.051] (1.76x; vs diverse-random 0.024: 1.74x) |
| stage2                  | class-diverse cap=2 |   3 | 0.675 [0.655, 0.695] (1.21x; vs diverse-random 0.640: 1.05x) | 0.110 [0.098, 0.123] (1.55x; vs diverse-random 0.081: 1.36x) |
| stage2                  | class-diverse cap=2 |   5 | 0.848 [0.832, 0.862] (1.21x; vs diverse-random 0.903: 0.94x) | 0.173 [0.158, 0.188] (1.47x; vs diverse-random 0.164: 1.05x) |
| stage3 (threshold 4.00) | baseline order      |   1 | 0.421 [0.398, 0.446] (1.54x)                                 | 0.050 [0.040, 0.060] (2.10x)                                 |
| stage3 (threshold 4.00) | baseline order      |   3 | 0.531 [0.509, 0.554] (0.96x)                                 | 0.126 [0.110, 0.140] (1.78x)                                 |
| stage3 (threshold 4.00) | baseline order      |   5 | 0.615 [0.594, 0.638] (0.88x)                                 | 0.205 [0.186, 0.223] (1.74x)                                 |
| stage3 (threshold 4.00) | class-diverse cap=1 |   1 | 0.421 [0.398, 0.446] (1.54x; vs diverse-random 0.271: 1.55x) | 0.050 [0.040, 0.060] (2.10x; vs diverse-random 0.024: 2.08x) |
| stage3 (threshold 4.00) | class-diverse cap=1 |   3 | 0.870 [0.855, 0.886] (1.57x; vs diverse-random 0.874: 1.00x) | 0.116 [0.102, 0.130] (1.64x; vs diverse-random 0.105: 1.11x) |
| stage3 (threshold 4.00) | class-diverse cap=1 |   5 | 0.988 [0.984, 0.993] (1.41x; vs diverse-random 0.987: 1.00x) | 0.191 [0.172, 0.208] (1.61x; vs diverse-random 0.159: 1.20x) |
| stage3 (threshold 4.00) | class-diverse cap=2 |   1 | 0.421 [0.398, 0.446] (1.54x; vs diverse-random 0.273: 1.54x) | 0.050 [0.040, 0.060] (2.10x; vs diverse-random 0.024: 2.07x) |
| stage3 (threshold 4.00) | class-diverse cap=2 |   3 | 0.689 [0.666, 0.710] (1.24x; vs diverse-random 0.640: 1.08x) | 0.124 [0.109, 0.140] (1.75x; vs diverse-random 0.081: 1.54x) |
| stage3 (threshold 4.00) | class-diverse cap=2 |   5 | 0.876 [0.862, 0.892] (1.25x; vs diverse-random 0.903: 0.97x) | 0.185 [0.167, 0.203] (1.57x; vs diverse-random 0.164: 1.13x) |