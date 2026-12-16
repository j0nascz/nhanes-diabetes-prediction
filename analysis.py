"""
Predicting diabetes from routine health data (NHANES 2011/12)
==============================================================

Compares three classification models against a simple age-only baseline:
  - Logistic regression (interpretable, statistical standard)
  - Random forest
  - Gradient boosting (HistGradientBoosting)

Evaluation:
  - Stratified 80/20 train/test split
  - 5-fold cross-validation on the training set (ROC-AUC, PR-AUC, Brier score)
  - Final evaluation on the untouched test set, incl. bootstrap 95% CIs
  - Screening threshold chosen on the training set (sensitivity >= 80%)

Run:  python analysis.py
"""
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
# a handful of rare "Unbekannt" answers appear only in some CV folds; ignoring them is intended
warnings.filterwarnings("ignore", message="Found unknown categories")
ROOT = Path(__file__).parent
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

# --------------------------------------------------------------------------
# 1. Data and features
# --------------------------------------------------------------------------
df = pd.read_csv(ROOT / "data" / "nhanes_clean.csv")
df = df[df["Diabetes_binär"].notna()].copy()          # 302 rows without outcome
y = (df["Diabetes_binär"] == "Ja").astype(int).to_numpy()

# Only information you could collect in a routine check-up.
# Deliberately NOT used: lab values that define diabetes, and other diagnoses
# (heart disease, stroke, ...), which are often consequences of diabetes.
NUMERIC = ["Alter", "BMI", "rr_sys", "rr_dia", "hdl", "Schlafdauer",
           "educ", "increl"]
CATEGORICAL = ["Geschlecht", "Ethnische_Zugehörigkeit", "Raucher",
               "rel_diab", "sleep_probl"]
# reference category per categorical feature (odds ratios are relative to it)
REFERENCE = ["männlich", "Weiß", "Nichtraucher", "False", "False"]

X = df[NUMERIC + CATEGORICAL].copy()
for c in CATEGORICAL:                     # booleans / NaN -> plain strings
    X[c] = X[c].astype("object").where(X[c].notna(), "Unbekannt").astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

# --------------------------------------------------------------------------
# 2. Models (preprocessing lives inside the pipeline -> no data leakage)
# --------------------------------------------------------------------------
def preprocessor(scale=True):
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop=REFERENCE), CATEGORICAL),
    ])

models = {
    "Baseline (age only)": Pipeline([
        ("prep", ColumnTransformer([("age", StandardScaler(), ["Alter"])])),
        ("clf", LogisticRegression())]),
    "Logistic regression": Pipeline([
        ("prep", preprocessor()), ("clf", LogisticRegression(max_iter=2000))]),
    "Random forest": Pipeline([
        ("prep", preprocessor(scale=False)),
        ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=5,
                                       n_jobs=-1, random_state=SEED))]),
    "Gradient boosting": Pipeline([
        ("prep", preprocessor(scale=False)),
        ("clf", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
                                               max_leaf_nodes=15, l2_regularization=1.0,
                                               early_stopping=True, random_state=SEED))]),
}

# --------------------------------------------------------------------------
# 3. Cross-validation on the training set
# --------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
           "brier": "neg_brier_score"}
cv_rows = []
for name, model in models.items():
    s = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
    cv_rows.append({"model": name,
                    "CV ROC-AUC": f"{s['test_roc_auc'].mean():.3f} ± {s['test_roc_auc'].std():.3f}",
                    "CV PR-AUC": f"{s['test_pr_auc'].mean():.3f} ± {s['test_pr_auc'].std():.3f}",
                    "CV Brier": f"{-s['test_brier'].mean():.3f}"})
cv_table = pd.DataFrame(cv_rows)

# --------------------------------------------------------------------------
# 4. Final evaluation on the test set
# --------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
boot_idx = [rng.integers(0, len(y_test), len(y_test)) for _ in range(1000)]

def bootstrap_ci(metric, y_true, p):
    vals = [metric(y_true[i], p[i]) for i in boot_idx if y_true[i].min() != y_true[i].max()]
    return np.percentile(vals, [2.5, 97.5])

test_rows, probs = [], {}
for name, model in models.items():
    # threshold chosen on out-of-fold training predictions, NOT on the test set
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, thr = roc_curve(y_train, oof)
    threshold = thr[np.argmax(tpr >= 0.80)]

    model.fit(X_train, y_train)
    p = model.predict_proba(X_test)[:, 1]
    probs[name] = p
    tn, fp, fn, tp = confusion_matrix(y_test, (p >= threshold).astype(int)).ravel()
    auc_lo, auc_hi = bootstrap_ci(roc_auc_score, y_test, p)
    test_rows.append({"model": name,
                      "Test ROC-AUC (95% CI)": f"{roc_auc_score(y_test, p):.3f} [{auc_lo:.3f}–{auc_hi:.3f}]",
                      "Test PR-AUC": f"{average_precision_score(y_test, p):.3f}",
                      "Brier": f"{brier_score_loss(y_test, p):.3f}",
                      "Sensitivity": f"{tp / (tp + fn):.0%}",
                      "Specificity": f"{tn / (tn + fp):.0%}"})
test_table = pd.DataFrame(test_rows)

prevalence = y_test.mean()
with open(RES / "metrics.md", "w") as f:
    f.write(f"Training: {len(y_train)} people, test: {len(y_test)} people, "
            f"diabetes prevalence in test set: {prevalence:.1%}\n\n")
    f.write("## Cross-validation (training set, mean ± SD over 5 folds)\n\n")
    f.write(cv_table.to_markdown(index=False) + "\n\n")
    f.write("## Test set\n\nSensitivity/specificity at a threshold chosen on the "
            "training set to reach >= 80% sensitivity.\n\n")
    f.write(test_table.to_markdown(index=False) + "\n")
print(cv_table.to_string(index=False)); print(); print(test_table.to_string(index=False))

# --------------------------------------------------------------------------
# 5. Figures
# --------------------------------------------------------------------------
COLORS = {"Baseline (age only)": "#9E9E9E", "Logistic regression": "#1F5A85",
          "Random forest": "#2E9E6B", "Gradient boosting": "#D9822B"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})

# ROC + PR curves
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
for name, p in probs.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    a1.plot(fpr, tpr, color=COLORS[name], lw=2,
            label=f"{name} (AUC {roc_auc_score(y_test, p):.2f})")
    prec, rec, _ = precision_recall_curve(y_test, p)
    a2.plot(rec, prec, color=COLORS[name], lw=2,
            label=f"{name} (AP {average_precision_score(y_test, p):.2f})")
a1.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", lw=1)
a1.set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
a2.axhline(prevalence, ls="--", color="#BBBBBB", lw=1)
a2.text(0.98, prevalence + 0.015, f"prevalence {prevalence:.0%}", ha="right",
        color="#888888", fontsize=8)
a2.set(title="Precision-recall curve (test set)", xlabel="Recall", ylabel="Precision")
for a in (a1, a2):
    a.legend(frameon=False, fontsize=8, loc="lower right" if a is a1 else "upper right")
fig.tight_layout(); fig.savefig(FIG / "roc_pr_curves.png"); plt.close(fig)

# Calibration
fig, ax = plt.subplots(figsize=(5.2, 4.6))
for name in ["Logistic regression", "Random forest", "Gradient boosting"]:
    frac, mean_pred = calibration_curve(y_test, probs[name], n_bins=8, strategy="quantile")
    ax.plot(mean_pred, frac, "o-", color=COLORS[name], lw=2, ms=4, label=name)
ax.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", lw=1, label="perfectly calibrated")
lim = 0.6
ax.set(xlim=(0, lim), ylim=(0, lim), title="Calibration (test set)",
       xlabel="Predicted probability", ylabel="Observed share with diabetes")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "calibration.png"); plt.close(fig)

# Odds ratios of the logistic regression, with bootstrap 95% CIs
# (refit the full pipeline on 200 bootstrap samples of the training set)
from sklearn.base import clone
lr = models["Logistic regression"]
names = lr.named_steps["prep"].get_feature_names_out()
boot_coefs = []
for _ in range(200):
    i = rng.integers(0, len(y_train), len(y_train))
    m = clone(lr).fit(X_train.iloc[i], y_train[i])
    # feature sets can differ slightly between samples (e.g. missing-value indicators),
    # so coefficients are matched by name
    boot_coefs.append(pd.Series(m.named_steps["clf"].coef_[0],
                                index=m.named_steps["prep"].get_feature_names_out()))
boot = np.exp(pd.DataFrame(boot_coefs)[names])
odds = pd.DataFrame({"feature": names, "OR": np.exp(lr.named_steps["clf"].coef_[0]),
                     "CI_low": boot.quantile(0.025).to_numpy(),
                     "CI_high": boot.quantile(0.975).to_numpy()})
LABELS = {
    "num__Alter": "Age (+1 SD)", "num__BMI": "BMI (+1 SD)",
    "num__rr_sys": "Systolic BP (+1 SD)", "num__rr_dia": "Diastolic BP (+1 SD)",
    "num__hdl": "HDL cholesterol (+1 SD)", "num__Schlafdauer": "Sleep duration (+1 SD)",
    "num__educ": "Education level (+1 SD)", "num__increl": "Income level (+1 SD)",
    "cat__Geschlecht_weiblich": "Female (vs. male)",
    "cat__Ethnische_Zugehörigkeit_Schwarz": "Black (vs. White)",
    "cat__Ethnische_Zugehörigkeit_Hispanisch": "Hispanic (vs. White)",
    "cat__Ethnische_Zugehörigkeit_Andere/Gemischt": "Other/mixed (vs. White)",
    "cat__Raucher_Raucht täglich": "Smokes daily (vs. non-smoker)",
    "cat__Raucher_Raucht gelegentlich": "Smokes occasionally (vs. non-smoker)",
    "cat__rel_diab_True": "Family history of diabetes",
    "cat__sleep_probl_True": "Reported sleep problems",
}
odds = odds[odds["feature"].isin(LABELS)].copy()
odds["feature"] = odds["feature"].map(LABELS)
odds = odds.sort_values("OR")
odds.round(3).to_csv(RES / "odds_ratios.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 5.4))
ypos = np.arange(len(odds))
clear = (odds["CI_low"] > 1) | (odds["CI_high"] < 1)
color = np.where(~clear, "#9E9E9E", np.where(odds["OR"] > 1, "#1F5A85", "#C0504D"))
ax.hlines(ypos, odds["CI_low"], odds["CI_high"], color=color, lw=2)
ax.scatter(odds["OR"], ypos, color=color, s=36, zorder=3)
ax.axvline(1, color="#555555", lw=1)
ax.set_xscale("log")
ticks = [0.25, 0.5, 1, 2, 4, 8]
ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
ax.set_yticks(ypos); ax.set_yticklabels(odds["feature"])
ax.set(title="Logistic regression: odds ratios with 95% bootstrap CI",
       xlabel="Odds ratio (log scale)  ·  grey = CI includes 1")
fig.tight_layout(); fig.savefig(FIG / "odds_ratios.png"); plt.close(fig)

# Permutation importance for the best tree model
best_tree = max(["Random forest", "Gradient boosting"],
                key=lambda n: roc_auc_score(y_test, probs[n]))
imp = permutation_importance(models[best_tree], X_test, y_test, scoring="roc_auc",
                             n_repeats=20, random_state=SEED, n_jobs=-1)
PRETTY = {"Alter": "Age", "rel_diab": "Family history", "BMI": "BMI", "rr_sys": "Systolic BP",
          "rr_dia": "Diastolic BP", "hdl": "HDL cholesterol", "educ": "Education",
          "increl": "Income", "sleep_probl": "Sleep problems", "Schlafdauer": "Sleep duration",
          "Geschlecht": "Sex", "Ethnische_Zugehörigkeit": "Ethnicity", "Raucher": "Smoking"}
imp_df = (pd.DataFrame({"feature": X_test.columns.map(PRETTY), "importance": imp.importances_mean,
                        "sd": imp.importances_std})
          .sort_values("importance"))
imp_df.to_csv(RES / "permutation_importance.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(imp_df["feature"], imp_df["importance"], xerr=imp_df["sd"],
        color=COLORS[best_tree], ecolor="#666666")
ax.set(title=f"{best_tree}: permutation importance (test set)",
       xlabel="Drop in ROC-AUC when the feature is shuffled")
fig.tight_layout(); fig.savefig(FIG / "permutation_importance.png"); plt.close(fig)

print(f"\nDone. Figures in {FIG}, tables in {RES}.")
