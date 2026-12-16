Training: 3758 people, test: 940 people, diabetes prevalence in test set: 13.1%

## Cross-validation (training set, mean ± SD over 5 folds)

| model               | CV ROC-AUC    | CV PR-AUC     |   CV Brier |
|:--------------------|:--------------|:--------------|-----------:|
| Baseline (age only) | 0.745 ± 0.029 | 0.243 ± 0.033 |      0.106 |
| Logistic regression | 0.847 ± 0.006 | 0.473 ± 0.031 |      0.089 |
| Random forest       | 0.843 ± 0.011 | 0.478 ± 0.023 |      0.089 |
| Gradient boosting   | 0.847 ± 0.013 | 0.486 ± 0.026 |      0.087 |

## Test set

Sensitivity/specificity at a threshold chosen on the training set to reach >= 80% sensitivity.

| model               | Test ROC-AUC (95% CI)   |   Test PR-AUC |   Brier | Sensitivity   | Specificity   |
|:--------------------|:------------------------|--------------:|--------:|:--------------|:--------------|
| Baseline (age only) | 0.804 [0.769–0.838]     |         0.299 |   0.1   | 88%           | 61%           |
| Logistic regression | 0.858 [0.828–0.887]     |         0.478 |   0.088 | 82%           | 74%           |
| Random forest       | 0.847 [0.815–0.878]     |         0.475 |   0.09  | 81%           | 73%           |
| Gradient boosting   | 0.841 [0.808–0.872]     |         0.451 |   0.091 | 76%           | 75%           |
