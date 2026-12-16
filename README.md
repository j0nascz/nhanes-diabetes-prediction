# Predicting Diabetes from Routine Health Data (NHANES)

Can diabetes be detected using only information from a routine check-up — age, BMI, blood pressure, cholesterol, family history and a few lifestyle questions?
This project compares a **logistic regression**, a **random forest** and **gradient boosting** against an **age-only baseline**, with a strong focus on clean evaluation.

**Main result:** All three models clearly beat the baseline (test ROC-AUC 0.80 → 0.86). The simple logistic regression performs as well as the tree-based models and is easier to interpret. At a screening threshold that catches 82% of people with diabetes, it correctly rules out 74% of people without diabetes.

![ROC and precision-recall curves](figures/roc_pr_curves.png)

## Data

- **Source:** [NHANES 2011–2012](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/default.aspx?BeginYear=2011) (US National Health and Nutrition Examination Survey), a 5,000-person sample cleaned in an [earlier group project](https://github.com/j0nascz/PRAXISPROJEKT-GRUPPE-F-NHANES).
- **Outcome:** `Diabetes_binär`, i.e. diabetes or prediabetes (yes/no). 4,698 people with a known outcome, 13% positive.
- **Features (13):** age, sex, ethnicity, BMI, systolic and diastolic blood pressure, HDL cholesterol, family history of diabetes, sleep duration, sleep problems, smoking status, education, income.

Two kinds of variables are deliberately **excluded**: lab values that define diabetes, and other diagnoses such as heart disease or stroke, which are often *consequences* of diabetes. Including them would make the model look better than it would be in a real screening situation.

## Method

1. **Stratified 80/20 split** into training (3,758) and test set (940). The test set is used only once, at the very end.
2. **Preprocessing inside a scikit-learn pipeline:** median imputation with missing-value indicators, standardization, one-hot encoding. Because it is part of the pipeline, it is fitted only on training data in every fold, so there is no data leakage.
3. **5-fold stratified cross-validation** on the training set to compare models.
4. **Screening threshold** chosen on out-of-fold training predictions so that sensitivity is at least 80%, then applied unchanged to the test set.
5. **Test evaluation** with 1,000 bootstrap resamples for 95% confidence intervals.

Metrics:
- **ROC-AUC:** how well the model ranks sick above healthy people.
- **PR-AUC:** more informative than ROC-AUC when the positive class is rare (13% here).
- **Brier score:** how accurate the predicted probabilities are; lower is better.

## Results

| Model | CV ROC-AUC | Test ROC-AUC (95% CI) | Test PR-AUC | Brier | Sensitivity | Specificity |
|:--|:--|:--|--:|--:|--:|--:|
| Baseline (age only) | 0.745 ± 0.029 | 0.804 [0.769–0.838] | 0.299 | 0.100 | 88% | 61% |
| **Logistic regression** | **0.847 ± 0.006** | **0.858 [0.828–0.887]** | **0.478** | **0.088** | **82%** | **74%** |
| Random forest | 0.843 ± 0.011 | 0.847 [0.815–0.878] | 0.475 | 0.090 | 81% | 73% |
| Gradient boosting | 0.847 ± 0.013 | 0.841 [0.808–0.872] | 0.451 | 0.091 | 76% | 75% |

Full tables: [`results/metrics.md`](results/metrics.md)

**Interpretation**
- Adding health and lifestyle information to age raises the ROC-AUC by about 0.05 and **improves PR-AUC by over 50%** (0.30 → 0.48).
- The three models are statistically indistinguishable: their confidence intervals overlap heavily. With mostly linear, well-known risk factors, the extra flexibility of tree models does not pay off. **Logistic regression is the best choice here**: it is equally accurate and fully interpretable.
- All models are **well calibrated**: a predicted risk of 25% corresponds to about 25% observed diabetes cases.

![Calibration](figures/calibration.png)

### What drives the risk?

![Odds ratios](figures/odds_ratios.png)

The strongest risk factors are a **family history of diabetes** (odds roughly 4× higher), **age** (2.8× per standard deviation, about 19 years), **ethnicity** and **BMI**. Higher **HDL cholesterol** goes along with lower risk. The random forest's permutation importance shows the same ranking, with age and family history clearly in front:

![Permutation importance](figures/permutation_importance.png)

## Limitations

- **Associations, not causes.** The data are cross-sectional. Some effects probably reflect *treatment after diagnosis*: people who know they have diabetes may receive blood-pressure medication or quit smoking. This would explain why lower diastolic pressure and smoking appear protective.
- **No survey weights.** NHANES oversamples certain groups. Results describe this sample, not the US population.
- **Missing data:** smoking status is missing for about 60% of people. Missingness is handled by explicit "unknown" categories and indicators, not by dropping rows.
- **Prediabetes** is merged into the positive class, following the definition from the group project.

## How to run

```bash
pip install -r requirements.txt
python analysis.py
```

The script regenerates all figures in `figures/` and tables in `results/` in about a minute.

## Repository structure

```
├── analysis.py          # full pipeline: data → models → evaluation → figures
├── data/
│   └── nhanes_clean.csv # cleaned NHANES sample (5,000 people, 62 variables)
├── figures/             # ROC/PR curves, calibration, odds ratios, feature importance
├── results/             # metric tables, odds ratios, permutation importance
└── requirements.txt
```

**Tools:** Python · pandas · scikit-learn · matplotlib
