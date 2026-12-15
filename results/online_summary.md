# Online learning

## Mean (std) over streams

|                                 |   ('accuracy', 'mean') |   ('accuracy', 'std') |   ('f1', 'mean') |   ('f1', 'std') |   ('recall', 'mean') |   ('recall', 'std') |   ('roc_auc', 'mean') |   ('roc_auc', 'std') |   ('post_drift_accuracy', 'mean') |   ('post_drift_accuracy', 'std') |   ('post_drift_auc', 'mean') |   ('post_drift_auc', 'std') |
|:--------------------------------|-----------------------:|----------------------:|-----------------:|----------------:|---------------------:|--------------------:|----------------------:|---------------------:|----------------------------------:|---------------------------------:|-----------------------------:|----------------------------:|
| ('random', 'static')            |                  0.666 |                 0.015 |            0.285 |           0.055 |                0.208 |               0.058 |                 0.633 |                0.028 |                           nan     |                          nan     |                      nan     |                     nan     |
| ('random', 'retrain_all')       |                  0.676 |                 0.013 |            0.349 |           0.016 |                0.265 |               0.014 |                 0.654 |                0.013 |                           nan     |                          nan     |                      nan     |                     nan     |
| ('random', 'sliding_window')    |                  0.682 |                 0.016 |            0.329 |           0.052 |                0.241 |               0.05  |                 0.643 |                0.025 |                           nan     |                          nan     |                      nan     |                     nan     |
| ('random', 'weighted_majority') |                  0.683 |                 0.014 |            0.307 |           0.055 |                0.217 |               0.049 |                 0.646 |                0.022 |                           nan     |                          nan     |                      nan     |                     nan     |
| ('random', 'dynamic_wm')        |                  0.685 |                 0.017 |            0.243 |           0.047 |                0.156 |               0.037 |                 0.663 |                0.022 |                           nan     |                          nan     |                      nan     |                     nan     |
| ('random', 'wm_beta0.5')        |                  0.65  |                 0.036 |            0.397 |           0.051 |                0.351 |               0.044 |                 0.598 |                0.03  |                           nan     |                          nan     |                      nan     |                     nan     |
| ('random', 'wm_beta0.7')        |                  0.671 |                 0.033 |            0.364 |           0.056 |                0.286 |               0.044 |                 0.624 |                0.029 |                           nan     |                          nan     |                      nan     |                     nan     |
| ('random', 'wm_beta0.97')       |                  0.674 |                 0.015 |            0.282 |           0.055 |                0.198 |               0.051 |                 0.638 |                0.026 |                           nan     |                          nan     |                      nan     |                     nan     |
| ('drift', 'static')             |                  0.679 |                 0.028 |            0.337 |           0.086 |                0.257 |               0.088 |                 0.645 |                0.035 |                             0.643 |                            0.06  |                        0.629 |                       0.094 |
| ('drift', 'retrain_all')        |                  0.666 |                 0.019 |            0.327 |           0.045 |                0.249 |               0.045 |                 0.651 |                0.021 |                             0.615 |                            0.047 |                        0.645 |                       0.047 |
| ('drift', 'sliding_window')     |                  0.669 |                 0.013 |            0.298 |           0.036 |                0.215 |               0.032 |                 0.627 |                0.033 |                             0.613 |                            0.054 |                        0.612 |                       0.054 |
| ('drift', 'weighted_majority')  |                  0.682 |                 0.024 |            0.318 |           0.086 |                0.233 |               0.082 |                 0.652 |                0.033 |                             0.641 |                            0.049 |                        0.655 |                       0.087 |
| ('drift', 'dynamic_wm')         |                  0.679 |                 0.015 |            0.23  |           0.048 |                0.148 |               0.04  |                 0.666 |                0.031 |                             0.615 |                            0.031 |                        0.704 |                       0.051 |
| ('drift', 'wm_beta0.5')         |                  0.639 |                 0.019 |            0.372 |           0.036 |                0.329 |               0.052 |                 0.586 |                0.029 |                             0.615 |                            0.082 |                        0.614 |                       0.092 |
| ('drift', 'wm_beta0.7')         |                  0.661 |                 0.031 |            0.357 |           0.059 |                0.289 |               0.065 |                 0.614 |                0.027 |                             0.615 |                            0.082 |                        0.627 |                       0.09  |
| ('drift', 'wm_beta0.97')        |                  0.681 |                 0.021 |            0.328 |           0.078 |                0.244 |               0.08  |                 0.649 |                0.034 |                             0.637 |                            0.047 |                        0.641 |                       0.097 |

## Each strategy vs. static, paired over the same streams

| scenario   | strategy          | metric              |   static |   strategy_mean |    diff |   streams_won |   n_streams |   paired_t_p |
|:-----------|:------------------|:--------------------|---------:|----------------:|--------:|--------------:|------------:|-------------:|
| random     | retrain_all       | accuracy            |   0.6657 |          0.6762 |  0.0105 |             6 |          10 |       0.0349 |
| random     | retrain_all       | f1                  |   0.2854 |          0.3492 |  0.0638 |             8 |          10 |       0.0067 |
| random     | retrain_all       | roc_auc             |   0.6334 |          0.654  |  0.0207 |             8 |          10 |       0.0189 |
| random     | sliding_window    | accuracy            |   0.6657 |          0.6819 |  0.0162 |             8 |          10 |       0.0346 |
| random     | sliding_window    | f1                  |   0.2854 |          0.3291 |  0.0437 |             8 |          10 |       0.1552 |
| random     | sliding_window    | roc_auc             |   0.6334 |          0.6435 |  0.0101 |             5 |          10 |       0.4685 |
| random     | weighted_majority | accuracy            |   0.6657 |          0.6834 |  0.0177 |             9 |          10 |       0.0026 |
| random     | weighted_majority | f1                  |   0.2854 |          0.307  |  0.0216 |             7 |          10 |       0.0954 |
| random     | weighted_majority | roc_auc             |   0.6334 |          0.6459 |  0.0125 |             9 |          10 |       0.0033 |
| random     | dynamic_wm        | accuracy            |   0.6657 |          0.6848 |  0.0191 |             8 |          10 |       0.0029 |
| random     | dynamic_wm        | f1                  |   0.2854 |          0.2434 | -0.042  |             2 |          10 |       0.0086 |
| random     | dynamic_wm        | roc_auc             |   0.6334 |          0.6632 |  0.0299 |            10 |          10 |       0.0007 |
| drift      | retrain_all       | accuracy            |   0.6787 |          0.6664 | -0.0123 |             2 |          10 |       0.0985 |
| drift      | retrain_all       | f1                  |   0.3372 |          0.3275 | -0.0097 |             4 |          10 |       0.6947 |
| drift      | retrain_all       | roc_auc             |   0.6453 |          0.6507 |  0.0055 |             7 |          10 |       0.5143 |
| drift      | retrain_all       | post_drift_accuracy |   0.6435 |          0.6152 | -0.0283 |             2 |          10 |       0.2066 |
| drift      | retrain_all       | post_drift_auc      |   0.6286 |          0.6453 |  0.0167 |             5 |          10 |       0.5911 |
| drift      | sliding_window    | accuracy            |   0.6787 |          0.669  | -0.0097 |             4 |          10 |       0.2366 |
| drift      | sliding_window    | f1                  |   0.3372 |          0.2984 | -0.0388 |             3 |          10 |       0.2266 |
| drift      | sliding_window    | roc_auc             |   0.6453 |          0.6267 | -0.0186 |             3 |          10 |       0.2225 |
| drift      | sliding_window    | post_drift_accuracy |   0.6435 |          0.613  | -0.0304 |             4 |          10 |       0.368  |
| drift      | sliding_window    | post_drift_auc      |   0.6286 |          0.6118 | -0.0168 |             5 |          10 |       0.692  |
| drift      | weighted_majority | accuracy            |   0.6787 |          0.6816 |  0.0029 |             5 |          10 |       0.4945 |
| drift      | weighted_majority | f1                  |   0.3372 |          0.3179 | -0.0193 |             3 |          10 |       0.0968 |
| drift      | weighted_majority | roc_auc             |   0.6453 |          0.6519 |  0.0066 |             8 |          10 |       0.0647 |
| drift      | weighted_majority | post_drift_accuracy |   0.6435 |          0.6413 | -0.0022 |             4 |          10 |       0.9009 |
| drift      | weighted_majority | post_drift_auc      |   0.6286 |          0.6548 |  0.0262 |             8 |          10 |       0.0148 |
| drift      | dynamic_wm        | accuracy            |   0.6787 |          0.6791 |  0.0004 |             5 |          10 |       0.9465 |
| drift      | dynamic_wm        | f1                  |   0.3372 |          0.2301 | -0.1071 |             0 |          10 |       0.0016 |
| drift      | dynamic_wm        | roc_auc             |   0.6453 |          0.6657 |  0.0205 |             8 |          10 |       0.0267 |
| drift      | dynamic_wm        | post_drift_accuracy |   0.6435 |          0.6152 | -0.0283 |             2 |          10 |       0.1636 |
| drift      | dynamic_wm        | post_drift_auc      |   0.6286 |          0.7039 |  0.0753 |             8 |          10 |       0.0093 |

## Weighted majority: sensitivity to beta (main runs use beta=0.9)

|                                 |   accuracy |   roc_auc |
|:--------------------------------|-----------:|----------:|
| ('drift', 'weighted_majority')  |      0.682 |     0.652 |
| ('drift', 'wm_beta0.5')         |      0.639 |     0.586 |
| ('drift', 'wm_beta0.7')         |      0.661 |     0.614 |
| ('drift', 'wm_beta0.97')        |      0.681 |     0.649 |
| ('random', 'weighted_majority') |      0.683 |     0.646 |
| ('random', 'wm_beta0.5')        |      0.65  |     0.598 |
| ('random', 'wm_beta0.7')        |      0.671 |     0.624 |
| ('random', 'wm_beta0.97')       |      0.674 |     0.638 |
