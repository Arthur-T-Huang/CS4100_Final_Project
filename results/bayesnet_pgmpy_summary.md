# bayesnet_pgmpy

## Cross-validated scores (mean ± std)

| model             | accuracy      | balanced_accuracy   | precision     | recall        | f1            | roc_auc       |   fit_seconds |
|:------------------|:--------------|:--------------------|:--------------|:--------------|:--------------|:--------------|--------------:|
| bn_naive_bayes    | 0.668 ± 0.047 | 0.6 ± 0.055         | 0.498 ± 0.096 | 0.4 ± 0.101   | 0.44 ± 0.086  | 0.673 ± 0.058 |          0.06 |
| bn_tan            | 0.685 ± 0.04  | 0.602 ± 0.05        | 0.532 ± 0.098 | 0.362 ± 0.099 | 0.425 ± 0.091 | 0.665 ± 0.048 |          0.9  |
| bn_hill_climb_bic | 0.713 ± 0.042 | 0.621 ± 0.045       | 0.641 ± 0.129 | 0.351 ± 0.096 | 0.441 ± 0.083 | 0.656 ± 0.055 |          2.14 |
| bn_hill_climb_aic | 0.693 ± 0.045 | 0.604 ± 0.048       | 0.571 ± 0.12  | 0.343 ± 0.087 | 0.421 ± 0.084 | 0.665 ± 0.036 |          3.51 |
| rf_tuned          | 0.694 ± 0.043 | 0.602 ± 0.051       | 0.574 ± 0.143 | 0.331 ± 0.101 | 0.411 ± 0.094 | 0.691 ± 0.057 |          2.44 |

## Paired comparisons

|    | metric   | baseline          | challenger        |   baseline_mean |   challenger_mean |   mean_diff |   folds_won |   n_folds |   corrected_p |
|---:|:---------|:------------------|:------------------|----------------:|------------------:|------------:|------------:|----------:|--------------:|
|  0 | roc_auc  | bn_naive_bayes    | bn_hill_climb_bic |          0.6734 |            0.6558 |     -0.0176 |          10 |        25 |        0.4957 |
|  1 | f1       | bn_naive_bayes    | bn_hill_climb_bic |          0.4395 |            0.4411 |      0.0016 |          17 |        25 |        0.9728 |
|  2 | roc_auc  | bn_tan            | bn_hill_climb_bic |          0.6649 |            0.6558 |     -0.0091 |          11 |        25 |        0.79   |
|  3 | f1       | bn_tan            | bn_hill_climb_bic |          0.4254 |            0.4411 |      0.0157 |          16 |        25 |        0.8061 |
|  4 | roc_auc  | bn_hill_climb_bic | bn_hill_climb_aic |          0.6558 |            0.6648 |      0.009  |          14 |        25 |        0.774  |
|  5 | f1       | bn_hill_climb_bic | bn_hill_climb_aic |          0.4411 |            0.4208 |     -0.0203 |          12 |        25 |        0.7457 |
|  6 | roc_auc  | rf_tuned          | bn_hill_climb_bic |          0.6913 |            0.6558 |     -0.0355 |           5 |        25 |        0.2161 |
|  7 | f1       | rf_tuned          | bn_hill_climb_bic |          0.4111 |            0.4411 |      0.03   |          16 |        25 |        0.6159 |
|  8 | roc_auc  | rf_tuned          | bn_tan            |          0.6913 |            0.6649 |     -0.0264 |           5 |        25 |        0.3861 |
|  9 | f1       | rf_tuned          | bn_tan            |          0.4111 |            0.4254 |      0.0144 |          14 |        25 |        0.7411 |

## Held out log likelihood per student

| model             |    mean |   std |
|:------------------|--------:|------:|
| bn_hill_climb_bic | -27.208 | 0.367 |
| bn_hill_climb_aic | -27.242 | 0.347 |
| bn_tan            | -27.434 | 0.346 |
| bn_naive_bayes    | -28.387 | 0.341 |

## Log likelihood: hill climbing (BIC) comapred to other networks

|    | baseline          | challenger        |   baseline_mean |   challenger_mean |   mean_diff |   folds_won |   n_folds |   corrected_p |
|---:|:------------------|:------------------|----------------:|------------------:|------------:|------------:|----------:|--------------:|
|  0 | bn_naive_bayes    | bn_hill_climb_bic |        -28.3867 |          -27.2083 |      1.1784 |          25 |        25 |        0      |
|  1 | bn_tan            | bn_hill_climb_bic |        -27.4342 |          -27.2083 |      0.2259 |          21 |        25 |        0.0558 |
|  2 | bn_hill_climb_aic | bn_hill_climb_bic |        -27.2418 |          -27.2083 |      0.0335 |          14 |        25 |        0.6425 |

## Markov blanket of at_risk

|           |   fraction_of_folds |
|:----------|--------------------:|
| failures  |                1    |
| absences  |                0.44 |
| higher    |                0.16 |
| romantic  |                0.08 |
| schoolsup |                0.08 |

## Edges learned by hill climbing and BIC

|                      |   fraction_of_folds |
|:---------------------|--------------------:|
| age - school         |                1    |
| at_risk - failures   |                1    |
| address - traveltime |                1    |
| sex - studytime      |                1    |
| Dalc - Walc          |                1    |
| Medu - Mjob          |                1    |
| Fedu - Medu          |                1    |
| age - guardian       |                1    |
| famsup - paid        |                1    |
| address - school     |                0.92 |
| higher - paid        |                0.92 |
| address - internet   |                0.92 |
| Walc - sex           |                0.8  |
| Pstatus - famsize    |                0.68 |
| famsup - school      |                0.68 |
| age - failures       |                0.64 |
| school - schoolsup   |                0.6  |
| freetime - sex       |                0.56 |
| absences - at_risk   |                0.44 |
| age - schoolsup      |                0.4  |
| Walc - goout         |                0.36 |
| failures - higher    |                0.28 |
| Mjob - internet      |                0.24 |
| absences - romantic  |                0.24 |
| internet - paid      |                0.24 |
| activities - school  |                0.2  |
| famsup - sex         |                0.2  |
| famsup - internet    |                0.16 |
| at_risk - higher     |                0.16 |
| nursery - paid       |                0.12 |
