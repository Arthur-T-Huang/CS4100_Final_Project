# baseline

## Cross-validated scores (mean ± std)

| model             | accuracy      | balanced_accuracy   | precision     | recall        | f1            | roc_auc       |   fit_seconds |
|:------------------|:--------------|:--------------------|:--------------|:--------------|:--------------|:--------------|--------------:|
| rf_phase1_default | 0.636 ± 0.056 | 0.556 ± 0.053       | 0.442 ± 0.113 | 0.323 ± 0.087 | 0.367 ± 0.083 | 0.628 ± 0.048 |          0.6  |
| rf_tuned          | 0.694 ± 0.043 | 0.602 ± 0.051       | 0.574 ± 0.143 | 0.331 ± 0.101 | 0.411 ± 0.094 | 0.691 ± 0.057 |          4.25 |
| gradient_boosting | 0.689 ± 0.051 | 0.611 ± 0.056       | 0.548 ± 0.13  | 0.382 ± 0.095 | 0.444 ± 0.095 | 0.672 ± 0.058 |          0.17 |

## Paired comparisons (quote corrected_p)

|    | metric   | baseline          | challenger        |   baseline_mean |   challenger_mean |   mean_diff |   folds_won |   folds_tied |   n_folds |   wilcoxon_p |   corrected_t |   corrected_p |
|---:|:---------|:------------------|:------------------|----------------:|------------------:|------------:|------------:|-------------:|----------:|-------------:|--------------:|--------------:|
|  0 | roc_auc  | rf_phase1_default | rf_tuned          |          0.6283 |            0.6913 |      0.063  |          23 |            0 |        25 |       0      |        1.7904 |        0.086  |
|  1 | f1       | rf_phase1_default | rf_tuned          |          0.3669 |            0.4111 |      0.0441 |          18 |            0 |        25 |       0.0903 |        0.7689 |        0.4495 |
|  2 | roc_auc  | rf_tuned          | gradient_boosting |          0.6913 |            0.6719 |     -0.0194 |           8 |            1 |        25 |       0.0082 |       -1.0715 |        0.2946 |
|  3 | f1       | rf_tuned          | gradient_boosting |          0.4111 |            0.4445 |      0.0334 |          16 |            0 |        25 |       0.0588 |        0.8472 |        0.4052 |
