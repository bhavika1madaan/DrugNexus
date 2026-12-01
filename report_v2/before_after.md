# FedNS-DDI: before vs after (bug-fixed, re-tuned re-run)

## Link prediction (filtered ranking over all drugs, 3 seeds x 5 folds, patient-cluster bootstrap)

| row      |   Before Hits@1 |   Before Hits@10 |   Before MRR | Before MRR [95% CI]   |   After Hits@1 |   After Hits@10 |   After MRR | After MRR [95% CI]   |   After MRR (per-edge) |   v2-code+old-HP MRR |   v2-code+old-HP MRR (per-edge) |
|:---------|----------------:|-----------------:|-------------:|:----------------------|---------------:|----------------:|------------:|:---------------------|-----------------------:|---------------------:|--------------------------------:|
| RND      |        nan      |         nan      |     nan      | nan                   |         0.0333 |          0.3261 |      0.1305 | 0.131 [0.124, 0.137] |                 0.1258 |               0.1305 |                          0.1258 |
| AA       |        nan      |         nan      |     nan      | nan                   |         0.3273 |          0.7392 |      0.4429 | 0.443 [0.415, 0.471] |                 0.4161 |               0.4429 |                          0.4161 |
| C0       |          0.0129 |           0.2    |       0.0827 | 0.083 [0.078, 0.088]  |         0.6257 |          0.9174 |      0.7355 | 0.736 [0.706, 0.769] |                 0.6455 |               0.0918 |                          0.1502 |
| C1       |          0.0198 |           0.2229 |       0.0978 | 0.098 [0.092, 0.103]  |         0.1523 |          0.7165 |      0.3023 | 0.302 [0.283, 0.324] |                 0.3362 |               0.1153 |                          0.1531 |
| C2       |          0.0217 |           0.2197 |       0.0972 | 0.097 [0.092, 0.102]  |         0.2097 |          0.7469 |      0.3643 | 0.364 [0.344, 0.385] |                 0.3679 |               0.1128 |                          0.1518 |
| C3       |          0.0176 |           0.2101 |       0.0956 | 0.096 [0.091, 0.100]  |         0.18   |          0.719  |      0.3467 | 0.347 [0.328, 0.366] |                 0.3666 |               0.1135 |                          0.1519 |
| C4       |          0.0139 |           0.2202 |       0.0944 | 0.094 [0.090, 0.099]  |         0.2495 |          0.8501 |      0.431  | 0.431 [0.409, 0.452] |                 0.3906 |               0.1175 |                          0.1545 |
| C5       |          0.0181 |           0.1851 |       0.0927 | 0.093 [0.088, 0.097]  |         0.4624 |          0.9267 |      0.6141 | 0.614 [0.587, 0.642] |                 0.5972 |               0.0955 |                          0.1585 |
| C6       |          0.041  |           0.5338 |       0.1945 | 0.194 [0.180, 0.209]  |         0.1813 |          0.7382 |      0.357  | 0.357 [0.336, 0.380] |                 0.4214 |               0.1939 |                          0.3282 |
| F0 (K=2) |          0      |           0.0258 |       0.0472 | 0.047 [0.046, 0.048]  |         0.6118 |          0.9301 |      0.7382 | 0.738 [0.710, 0.766] |                 0.4665 |               0.1575 |                          0.1542 |
| F0 (K=3) |          0      |           0.044  |       0.048  | 0.048 [0.047, 0.049]  |         0.654  |          0.9358 |      0.7568 | 0.757 [0.727, 0.787] |                 0.464  |               0.1808 |                          0.1619 |
| F0 (K=5) |          0      |           0.0456 |       0.0483 | 0.048 [0.047, 0.049]  |         0.5957 |          0.9462 |      0.7323 | 0.732 [0.704, 0.763] |                 0.4591 |               0.1474 |                          0.1557 |
| F1 (K=2) |          0      |           0.0832 |       0.0567 | 0.057 [0.056, 0.058]  |         0.3377 |          0.9351 |      0.538  | 0.538 [0.516, 0.558] |                 0.3604 |               0.1981 |                          0.1819 |
| F1 (K=3) |          0      |           0.0974 |       0.0575 | 0.057 [0.056, 0.059]  |         0.3352 |          0.9271 |      0.5366 | 0.537 [0.512, 0.560] |                 0.3632 |               0.2087 |                          0.1866 |
| F1 (K=5) |          0      |           0.125  |       0.0593 | 0.059 [0.058, 0.060]  |         0.4092 |          0.9342 |      0.5939 | 0.594 [0.568, 0.618] |                 0.3702 |               0.2263 |                          0.1866 |
| F2 (K=2) |          0      |           0.0568 |       0.0509 | 0.051 [0.050, 0.052]  |         0.609  |          0.928  |      0.7364 | 0.736 [0.709, 0.766] |                 0.4673 |               0.1763 |                          0.1575 |
| F2 (K=3) |          0      |           0.0668 |       0.053  | 0.053 [0.052, 0.054]  |         0.6289 |          0.9326 |      0.7491 | 0.749 [0.722, 0.775] |                 0.469  |               0.1811 |                          0.1696 |
| F2 (K=5) |          0      |           0.0846 |       0.0531 | 0.053 [0.052, 0.054]  |         0.6143 |          0.9327 |      0.743  | 0.743 [0.714, 0.771] |                 0.4653 |               0.167  |                          0.1617 |
| F3 (K=2) |          0      |           0.0563 |       0.0507 | 0.051 [0.050, 0.052]  |         0.5162 |          0.9461 |      0.6599 | 0.660 [0.633, 0.689] |                 0.4327 |               0.1724 |                          0.1584 |
| F3 (K=3) |          0      |           0.0668 |       0.0531 | 0.053 [0.052, 0.054]  |         0.5364 |          0.9461 |      0.6784 | 0.678 [0.653, 0.704] |                 0.4441 |               0.1825 |                          0.1691 |
| F3 (K=5) |          0      |           0.0846 |       0.0532 | 0.053 [0.052, 0.054]  |         0.5127 |          0.9366 |      0.6592 | 0.659 [0.631, 0.685] |                 0.4401 |               0.1763 |                          0.164  |


## Stage 2 efficacy model (patient-grouped 5-fold CV x 3 seeds; Stage 3 at the v4 0.90 precision target)

| model              |   AUROC |   S2 Top-1 |   S2 Top-3 |   S2 Top-5 |   S3 Top-1 |   S3 Top-3 |   S3 Top-5 |   S2 distinct rank-1 |
|:-------------------|--------:|-----------:|-----------:|-----------:|-----------:|-----------:|-----------:|---------------------:|
| v4 report (Before) |  0.7133 |     0.0357 |     0.0983 |     0.1374 |     0.0364 |     0.1156 |     0.1877 |                    6 |
| fedlr              |  0.7106 |     0.0354 |     0.0965 |     0.1376 |     0.0391 |     0.1157 |     0.1863 |                    7 |
| fedxgb_bag         |  0.7862 |     0.0402 |     0.1071 |     0.1819 |     0.0491 |     0.1236 |     0.2004 |                   17 |
| fedxgb_cyc         |  0.793  |     0.0382 |     0.1033 |     0.1653 |     0.0473 |     0.1268 |     0.1971 |                   33 |
| fedxgb_bag_wide    |  0.8106 |     0.0416 |     0.1109 |     0.185  |     0.0495 |     0.1252 |     0.205  |                   19 |
| fedens             |  0.863  |     0.0379 |     0.102  |     0.1722 |     0.0404 |     0.1068 |     0.1759 |                   38 |
| fedmlp             |  0.8545 |     0.0204 |     0.0723 |     0.127  |     0.0352 |     0.092  |     0.1488 |                   37 |


Random top-k reference on the same candidate sets: Top-1 0.024, Top-3 0.071, Top-5 0.118

## Recommender: Top-k with 95% patient-bootstrap CI, lift over random (x), responder vs non-responder Top-5

| model              | stage         | Top-1 [95% CI]       |   Top-1 lift | Top-3 [95% CI]       |   Top-3 lift | Top-5 [95% CI]       |   Top-5 lift |   Top-5 responders |   Top-5 non_responders |
|:-------------------|:--------------|:---------------------|-------------:|:---------------------|-------------:|:---------------------|-------------:|-------------------:|-----------------------:|
| v4 report (Before) | stage2        | 0.036 [0.029, 0.043] |         1.51 | 0.098 [0.086, 0.112] |         1.39 | 0.137 [0.122, 0.154] |         1.16 |              0.184 |                  0.097 |
| v4 report (Before) | stage3        | 0.036 [0.029, 0.044] |         1.54 | 0.116 [0.101, 0.131] |         1.63 | 0.188 [0.170, 0.206] |         1.59 |              0.216 |                  0.163 |
| fedlr              | stage2        | 0.035 [0.028, 0.043] |         1.5  | 0.096 [0.083, 0.110] |         1.36 | 0.138 [0.122, 0.154] |         1.16 |              0.186 |                  0.096 |
| fedlr              | stage3 (0.90) | 0.039 [0.032, 0.047] |         1.65 | 0.116 [0.101, 0.130] |         1.63 | 0.186 [0.168, 0.203] |         1.58 |              0.216 |                  0.16  |
| fedxgb_bag         | stage2        | 0.040 [0.032, 0.049] |         1.7  | 0.107 [0.095, 0.120] |         1.51 | 0.182 [0.167, 0.198] |         1.54 |              0.258 |                  0.116 |
| fedxgb_bag         | stage3 (0.90) | 0.049 [0.041, 0.058] |         2.08 | 0.124 [0.109, 0.139] |         1.74 | 0.200 [0.181, 0.219] |         1.7  |              0.233 |                  0.172 |
| fedxgb_cyc         | stage2        | 0.038 [0.031, 0.046] |         1.62 | 0.103 [0.091, 0.116] |         1.46 | 0.165 [0.151, 0.179] |         1.4  |              0.233 |                  0.106 |
| fedxgb_cyc         | stage3 (0.90) | 0.047 [0.039, 0.056] |         2    | 0.127 [0.113, 0.141] |         1.79 | 0.197 [0.181, 0.216] |         1.67 |              0.227 |                  0.171 |
| fedxgb_bag_wide    | stage2        | 0.042 [0.033, 0.051] |         1.76 | 0.111 [0.098, 0.124] |         1.56 | 0.185 [0.170, 0.201] |         1.57 |              0.265 |                  0.116 |
| fedxgb_bag_wide    | stage3 (0.90) | 0.050 [0.040, 0.060] |         2.1  | 0.125 [0.110, 0.140] |         1.77 | 0.205 [0.186, 0.223] |         1.74 |              0.248 |                  0.168 |
| fedens             | stage2        | 0.038 [0.031, 0.047] |         1.61 | 0.102 [0.091, 0.115] |         1.44 | 0.172 [0.158, 0.189] |         1.46 |              0.279 |                  0.079 |
| fedens             | stage3 (0.90) | 0.040 [0.033, 0.050] |         1.71 | 0.107 [0.094, 0.120] |         1.51 | 0.176 [0.160, 0.193] |         1.49 |              0.26  |                  0.103 |
| fedmlp             | stage2        | 0.020 [0.015, 0.027] |         0.87 | 0.072 [0.061, 0.085] |         1.02 | 0.127 [0.114, 0.142] |         1.08 |              0.197 |                  0.067 |
| fedmlp             | stage3 (0.90) | 0.035 [0.027, 0.043] |         1.49 | 0.092 [0.081, 0.104] |         1.3  | 0.149 [0.134, 0.164] |         1.26 |              0.21  |                  0.096 |


## Stage 3 safety threshold sweep (Adamic-Adar, held-out DDI pairs)

| model              |   target |   threshold |   heldout_auroc |   precision |   recall |   n_flagged |   final_top1 |   final_top3 |   final_top5 |
|:-------------------|---------:|------------:|----------------:|------------:|---------:|------------:|-------------:|-------------:|-------------:|
| v4 report (Before) |     0.9  |      4.9429 |          0.9436 |      0.9032 |   0.2828 |          31 |       0.0364 |       0.1156 |       0.1877 |
| fedxgb_bag_wide    |     0.9  |      4.9429 |          0.9436 |      0.9032 |   0.2828 |          31 |       0.0495 |       0.1252 |       0.205  |
| fedxgb_bag_wide    |     0.85 |      4.8248 |          0.9436 |      0.8649 |   0.3232 |          37 |       0.0495 |       0.1252 |       0.205  |
| fedxgb_bag_wide    |     0.8  |      4.0017 |          0.9436 |      0.8065 |   0.5051 |          62 |       0.0495 |       0.1259 |       0.205  |
| fedens             |     0.9  |      4.9429 |          0.9436 |      0.9032 |   0.2828 |          31 |       0.0404 |       0.1068 |       0.1759 |
| fedens             |     0.85 |      4.8248 |          0.9436 |      0.8649 |   0.3232 |          37 |       0.0404 |       0.1068 |       0.1759 |
| fedens             |     0.8  |      4.0017 |          0.9436 |      0.8065 |   0.5051 |          62 |       0.0404 |       0.1079 |       0.1761 |
| fedmlp             |     0.9  |      4.9429 |          0.9436 |      0.9032 |   0.2828 |          31 |       0.0352 |       0.092  |       0.1488 |
| fedmlp             |     0.85 |      4.8248 |          0.9436 |      0.8649 |   0.3232 |          37 |       0.0352 |       0.092  |       0.1488 |
| fedmlp             |     0.8  |      4.0017 |          0.9436 |      0.8065 |   0.5051 |          62 |       0.0354 |       0.092  |       0.1488 |


TreeSHAP additivity: max |sum(SHAP) - margin| over all folds = 1.74e-06

## How to read these results (findings and caveats)


**Link prediction.**
- The original C/F arms were under-trained (about 12 gradient steps centrally, about 15 per federated client), which is why they sat at or below random. With the bug fixes, reciprocal (symmetric) training triples, mini-batches and hyper-parameters chosen on inner validation splits only (dim 256, lr 1e-3, gamma 6, 64 negatives, 200 epochs, 25x5 federated rounds), C0 rises from MRR 0.083 to 0.736 and beats both the random (0.131) and Adamic-Adar (0.443) references under the same protocol in 15/15 paired runs (Wilcoxon p = 6e-5).
- Control: the same v2 code with the ORIGINAL hyper-parameters gives C0 = 0.092, i.e. the gain comes from training properly, not from the evaluation changes.
- Rule augmentation does NOT help a properly trained model: hand-crafted alpha (C4, F1) and constant/shuffled controls (C1-C3) are all significantly below C0/F0. The learned confidence head down-weights inferred edges (C5 mean alpha 0.07) and recovers most of the gap; in the federated setting the (now persisted and aggregated) head drives alpha to ~0 (F2 = F0 within noise). AA fusion (C6) also hurts. This is a negative result for the rule-weighting hypothesis and should be reported as such.
- Federated vs centralised: under the project's patient-weighted MRR, masked-FedAvg RotatE (F0 0.73-0.76) matches centralised C0 (0.736). Under plain per-edge MRR it is lower (0.46 vs 0.65), because each hospital only learns drugs its own patients receive; pairs of rarely prescribed drugs remain poorly trained. Both numbers are reported.
- Evaluation note: the query drug is excluded from its own candidate list and ties are ranked by mean rank (applies to every arm).

**Stage 2 efficacy (same leakage-free patient-grouped CV as v4; hyper-parameters chosen by inner CV on training folds only).**
- Federated XGBoost (bagging, wider grid) is the best recommender: OOF AUROC 0.713 -> 0.811, Stage-2 Top-5 0.137 -> 0.185, final (Stage-3) Top-5 0.188 -> 0.205 (lift over random 1.59x -> 1.74x), Top-1 0.036 -> 0.050, rank-1 diversity 21 -> 43 regimens.
- The federated MLP and the XGB+MLP ensemble reach higher AUROC (0.855 / 0.863) but rank regimens worse (MLP Stage-2 Top-5 0.127, near random 0.118): they mainly learn WHICH PATIENTS respond, not WHICH REGIMEN is best for a patient. AUROC alone would be misleading here.
- Top-k recall measures where the regimen actually given lands; it is bounded well below 1 because about half of given regimens did not work and should be ranked low. Responder vs non-responder Top-5 (0.248 vs 0.168 for the chosen model) shows the ranker separates worked from failed regimens.
- TreeSHAP explanations are exact (additivity error < 2e-6); top global drivers: initial stage, prior best response, EGFR status, age, ALK status, regimen-class x line.

**Stage 3 safety.** Lowering the held-out precision target from 0.90 to 0.80 lowers the Adamic-Adar threshold from 4.94 to 4.00, raises safety recall from 0.283 to 0.505 (precision 0.903 -> 0.806, flagged pairs 31 -> 62) with no loss in final Top-5 (0.205). The threshold is calibrated on mA_05's fold-0 held-out pair split.

No causal or clinical-efficacy claim is made; these are retrospective ranking metrics.
