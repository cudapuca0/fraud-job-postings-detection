# %% [markdown]
# # Feedback round: SMOTE and precision / recall
#
# Instructor feedback: *"Try SMOTE for class imbalance. Report precision and recall for models."*
#
# Same data, preprocessing, scam-operation groups and group-aware split as `notebooks/alex_group_split.py`
# (imported from `group_split_setup.py`). Everything is evaluated on scam operations the model has never seen.
#
# **Experiment 4 (imbalance handling).** Only 4.8% of postings are fraudulent. We compare five ways of handling
# that, for the two best models (linear SVM, logistic regression):
#
# | Strategy | What it does |
# |---|---|
# | None | train on the data as it is |
# | Class weights | errors on fraud cost more (`class_weight="balanced"`, what we used so far) |
# | Random oversampling | duplicate fraud postings in the training folds |
# | **SMOTE** | create synthetic fraud postings by interpolating between a fraud posting and its nearest fraud neighbours |
# | SMOTE + class weights | both |
#
# Oversampling happens **inside each training fold only**, after the TF-IDF features are built; validation and
# test folds are never resampled (resampling them would leak synthetic copies into evaluation).
#
# Hyperparameters tuned for every strategy with 5-fold `StratifiedGroupKFold` on PR-AUC: the model's `C`, and for
# the resamplers the target fraud:legit ratio (`sampling_strategy` 0.1, 0.25, 0.5, 1.0) and, for SMOTE, the number
# of neighbours `k_neighbors` (3, 5, 10).
#
# **Precision and recall.** For all four tuned models and every imbalance strategy we report precision, recall and
# F1 at three operating points: the model's default decision threshold, a threshold chosen on training data to
# maximise F1 (out-of-fold scores, so no test information is used), and the 5% review budget.
#
# Run from the repo root: `python notebooks/smote_precision_recall.py` (about 20-30 min on 2 cores).

# %%
import sys, io, contextlib, time, json, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else "notebooks")
with contextlib.redirect_stdout(io.StringIO()):
    from group_split_setup import *          # data, y, groups, SPLITS, make_features, evaluate, SEARCHES, ...
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve, average_precision_score
from joblib import Parallel, delayed

T0 = time.time()
def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)

G = SPLITS["group"]
tr, te = G["tr"], G["te"]
X_tr, X_te, y_tr, y_te = X_all.iloc[tr], X_all.iloc[te], y[tr], y[te]
g_tr = groups[tr]
log(f"train {len(tr):,} ({y_tr.mean():.1%} fraud) · test {len(te):,} ({y_te.mean():.1%} fraud)")

# Save the split so other notebooks (Qwen + LoRA on Colab, the Gradio app) use exactly the same postings.
assign = pd.DataFrame({"job_id": df["job_id"], "operation": groups, "fraudulent": y, "split": "train"})
assign.loc[te, "split"] = "test"
assign.to_csv(ROOT / "data" / "group_split_assignments.csv", index=False)

# %% [markdown]
# ## 1. Features are built once per fold (they do not depend on the imbalance strategy)

# %%
INNER = list(G["cv"].split(X_tr, y_tr, g_tr))

def fold_features(a, b, X, yy):
    ft = make_features("combined", ngram_range=(1, 2)).fit(X.iloc[a], yy[a])
    return ft.transform(X.iloc[a]).tocsr(), ft.transform(X.iloc[b]).tocsr()

CACHE = Parallel(n_jobs=N_JOBS)(delayed(fold_features)(a, b, X_tr, y_tr) for a, b in INNER)
log("inner-fold features ready")

# %% [markdown]
# ## 2. Imbalance strategies and their grids

# %%
def model(name, C, cw):
    if name == "Linear SVM":
        return LinearSVC(C=C, class_weight=cw, max_iter=5000)
    return LogisticRegression(C=C, class_weight=cw, max_iter=3000, solver="liblinear")

C_GRID = {"Linear SVM": [0.01, 0.1, 1], "Logistic regression": [0.1, 1, 10]}
RATIOS = [0.1, 0.25, 0.5, 1.0]

K_GRID = [3, 5, 10]
SPECS = [None] + [("ros", r, None) for r in RATIOS] + [("smote", r, k) for r in RATIOS for k in K_GRID]

def strategies_for(spec):
    """(strategy name, class_weight) pairs evaluated on one resampled training fold."""
    if spec is None:
        return [("None", None), ("Class weights", "balanced")]
    if spec[0] == "ros":
        return [("Random oversampling", None)]
    return [("SMOTE", None), ("SMOTE + class weights", "balanced")]

def resample(Xa, ya, spec):
    if spec is None:
        return Xa, ya
    kind, r, k = spec
    if r <= ya.mean() / (1 - ya.mean()):           # already at or above this ratio
        return Xa, ya
    sampler = (RandomOverSampler(sampling_strategy=r, random_state=RANDOM_STATE) if kind == "ros"
               else SMOTE(sampling_strategy=r, k_neighbors=k, random_state=RANDOM_STATE))
    return sampler.fit_resample(Xa, ya)

def fit_predict(name, C, cw, spec, Xa, ya, Xb):
    Xr, yr = resample(Xa, ya, spec)
    clf = model(name, C, cw).fit(Xr, yr)
    return get_scores(clf, Xb), clf

def fold_job(f, spec, Xa, ya, Xb, yb):
    """Resample one training fold once, then fit every model / C / class-weight setting on it."""
    Xr, yr = resample(Xa, ya, spec)
    out = []
    for name in C_GRID:
        for C in C_GRID[name]:
            for strategy, cw in strategies_for(spec):
                s = get_scores(model(name, C, cw).fit(Xr, yr), Xb)
                out.append(dict(model=name, strategy=strategy, C=C,
                                ratio=None if spec is None else spec[1], k=None if spec is None else spec[2],
                                fold=f, ap=average_precision_score(yb, s)))
    return out

jobs = [(f, spec, Xa, y_tr[a], Xb, y_tr[b]) for f, ((a, b), (Xa, Xb)) in enumerate(zip(INNER, CACHE))
        for spec in SPECS]
log(f"{len(SPECS)} resampling settings x 5 folds = {len(jobs)} jobs "
    f"({sum(len(strategies_for(s)) for s in SPECS) * 6} model settings in total)")
per_fold = pd.DataFrame([r for res in Parallel(n_jobs=N_JOBS)(delayed(fold_job)(*j) for j in jobs) for r in res])
grid = (per_fold.groupby(["model", "strategy", "C", "ratio", "k"], dropna=False)["ap"]
        .agg(cv_pr_auc="mean", cv_sd="std").reset_index())
grid.to_csv(RES_DIR / "smote_grid_all_settings.csv", index=False)
log(f"grid search done: {len(grid)} settings")

best = (grid.sort_values("cv_pr_auc", ascending=False).groupby(["model", "strategy"], sort=False).head(1)
        .sort_values(["model", "cv_pr_auc"], ascending=[True, False]))
best.round(4)

# %% [markdown]
# ## 3. Test fold: PR-AUC, precision, recall, F1 for every model and strategy
#
# Three operating points:
# * **Default threshold**: probability 0.5 (logistic regression, NB, forest) or decision value 0 (SVM).
# * **F1-optimal threshold**: chosen on *out-of-fold training scores*, then applied unchanged to the test fold.
# * **5% review budget**: flag the riskiest 5% of test postings (what a moderator team would do).

# %%
ft_full = make_features("combined", ngram_range=(1, 2)).fit(X_tr, y_tr)
F_tr, F_te = ft_full.transform(X_tr).tocsr(), ft_full.transform(X_te).tocsr()

def default_threshold(clf):
    return 0.5 if hasattr(clf, "predict_proba") else 0.0

def oof_scores(name, cw, spec, C):
    oof = np.zeros(len(tr))
    for (a, b), (Xa, Xb) in zip(INNER, CACHE):
        oof[b] = fit_predict(name, C, cw, spec, Xa, y_tr[a], Xb)[0]
    return oof

def f1_threshold(y_true, s):
    p, r, t = precision_recall_curve(y_true, s)
    f = 2 * p * r / np.clip(p + r, 1e-12, None)
    return t[np.nanargmax(f[:-1])]

def prf(y_true, flag):
    return (precision_score(y_true, flag, zero_division=0), recall_score(y_true, flag, zero_division=0),
            f1_score(y_true, flag, zero_division=0), int(flag.sum()))

def test_row(label, strategy, s_te, thr_default, thr_f1):
    k = int(round(REVIEW_BUDGET * len(s_te)))
    budget_flag = np.zeros(len(s_te), bool); budget_flag[np.argsort(-s_te)[:k]] = True
    row = dict(model=label, strategy=strategy, pr_auc=average_precision_score(y_te, s_te),
               roc_auc=roc_auc_score(y_te, s_te))
    for tag, flag in [("default", s_te >= thr_default), ("f1_opt", s_te >= thr_f1), ("top5", budget_flag)]:
        p, r, f, nflag = prf(y_te, flag)
        row.update({f"{tag}_precision": p, f"{tag}_recall": r, f"{tag}_f1": f, f"{tag}_flagged": nflag})
    return row

def strategy_spec(r):
    cw = "balanced" if "class weights" in r["strategy"].lower() else None
    spec = None
    if r["strategy"] == "Random oversampling":
        spec = ("ros", r["ratio"], None)
    elif r["strategy"].startswith("SMOTE"):
        spec = ("smote", r["ratio"], int(r["k"]))
    return cw, spec

def evaluate_best(r):
    cw, spec = strategy_spec(r)
    s_te, clf = fit_predict(r["model"], r["C"], cw, spec, F_tr, y_tr, F_te)
    thr = f1_threshold(y_tr, oof_scores(r["model"], cw, spec, r["C"]))
    return test_row(r["model"], r["strategy"], s_te, default_threshold(clf), thr), s_te

out = Parallel(n_jobs=N_JOBS)(delayed(evaluate_best)(r) for _, r in best.iterrows())
rows = [o[0] for o in out]
TEST_SCORES = {(o[0]["model"], o[0]["strategy"]): o[1] for o in out}

# The other two tuned models from Experiment 2 (their own feature pipelines), for a complete precision/recall table
exp2 = pd.read_csv(RES_DIR / "group_split_exp2.csv")
for name in ["Complement NB", "Random forest"]:
    params = eval(exp2[(exp2.split == "group") & (exp2.model == name)]["best params"].iloc[0])
    pipe, _ = SEARCHES[name]
    pipe = clone(pipe).set_params(**{f"clf__{k}": v for k, v in params.items()})
    oof = np.zeros(len(tr))
    for a, b in INNER:
        oof[b] = get_scores(clone(pipe).fit(X_tr.iloc[a], y_tr[a]), X_tr.iloc[b])
    pipe.fit(X_tr, y_tr)
    s_te = get_scores(pipe, X_te)
    cw = params.get("class_weight")
    rows.append(test_row(name, "Class weights" if cw else "None", s_te, 0.5, f1_threshold(y_tr, oof)))
    TEST_SCORES[(name, rows[-1]["strategy"])] = s_te
    log(f"{name} done")

test_tbl = pd.DataFrame(rows).merge(best[["model", "strategy", "C", "ratio", "k", "cv_pr_auc"]],
                                    on=["model", "strategy"], how="left")
test_tbl.to_csv(RES_DIR / "smote_test_precision_recall.csv", index=False)
cols = ["model", "strategy", "cv_pr_auc", "pr_auc", "default_precision", "default_recall", "f1_opt_precision",
        "f1_opt_recall", "f1_opt_f1", "top5_precision", "top5_recall"]
pd.set_option("display.width", 250)
print(test_tbl[cols].round(3).to_string(index=False))

# %% [markdown]
# ## 4. Robustness: best SMOTE vs class weights on all 5 outer group folds (linear SVM)
# The test fold above is one fold; scores swing between folds because a few large rings decide each one.

# %%
outer = list(StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE).split(X_all, y, groups))
def outer_run(k, a, b, r):
    ft = make_features("combined", ngram_range=(1, 2)).fit(X_all.iloc[a], y[a])
    Fa, Fb = ft.transform(X_all.iloc[a]).tocsr(), ft.transform(X_all.iloc[b]).tocsr()
    cw, spec = strategy_spec(r)
    s, _ = fit_predict(r["model"], r["C"], cw, spec, Fa, y[a], Fb)
    kk = int(round(REVIEW_BUDGET * len(s)))
    top = np.argsort(-s)[:kk]
    return dict(fold=k, model=r["model"], strategy=r["strategy"], pr_auc=average_precision_score(y[b], s),
                top5_recall=y[b][top].sum() / y[b].sum(), top5_precision=y[b][top].mean())

pick = best[(best.model == "Linear SVM") & best.strategy.isin(["Class weights", "SMOTE", "None"])]
folds = pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(outer_run)(k, a, b, r)
                                             for (k, (a, b)) in enumerate(outer) for _, r in pick.iterrows()))
folds.to_csv(RES_DIR / "smote_outer_folds.csv", index=False)
fold_summ = folds.groupby("strategy")[["pr_auc", "top5_recall", "top5_precision"]].agg(["mean", "std", "min", "max"])
print(fold_summ.round(3).to_string())
wins = folds.pivot(index="fold", columns="strategy", values="pr_auc")
print("Folds where SMOTE beats class weights:", int((wins["SMOTE"] > wins["Class weights"]).sum()), "of 5")
log("outer folds done")

# %% [markdown]
# ## 5. Figures for the report and slides

# %%
STRAT_ORDER = ["None", "Class weights", "Random oversampling", "SMOTE", "SMOTE + class weights"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, name in zip(axes, ["Linear SVM", "Logistic regression"]):
    t = test_tbl[test_tbl.model == name].set_index("strategy").reindex(STRAT_ORDER)
    xs = np.arange(len(STRAT_ORDER))
    ax.bar(xs - 0.2, t["cv_pr_auc"], 0.4, color=GREY_C, label="CV PR-AUC (training folds)")
    ax.bar(xs + 0.2, t["pr_auc"], 0.4, color=FRAUD_C, label="Test PR-AUC (unseen operations)")
    for x, v in zip(xs + 0.2, t["pr_auc"]):
        ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs); ax.set_xticklabels([s.replace(" + ", " +\n").replace(" ", "\n", 1) if len(s) > 12 else s
                                           for s in STRAT_ORDER], fontsize=8)
    ax.set_title(name); ax.set_ylim(0, 1)
axes[0].set_ylabel("PR-AUC"); axes[0].legend(fontsize=8, loc="upper left")
plt.suptitle("Handling class imbalance: SMOTE vs class weights vs oversampling (group split)", fontweight="bold")
savefig("13_smote_imbalance_strategies")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for key, color, ls in [(("Linear SVM", "Class weights"), FRAUD_C, "-"), (("Linear SVM", "SMOTE"), REAL_C, "--"),
                       (("Logistic regression", "Class weights"), "#555555", ":"),
                       (("Random forest", "None"), GREY_C, "-."), (("Complement NB", "None"), "#b7950b", "-.")]:
    if key in TEST_SCORES:
        p, r, _ = precision_recall_curve(y_te, TEST_SCORES[key])
        ax.plot(r, p, color=color, ls=ls, lw=2, label=f"{key[0]} · {key[1]} (AP {average_precision_score(y_te, TEST_SCORES[key]):.2f})")
ax.axhline(y_te.mean(), color="black", lw=0.8, ls="--"); ax.text(0.98, y_te.mean() + 0.01, "random", ha="right", fontsize=8)
ax.set_xlabel("Recall (share of fraud caught)"); ax.set_ylabel("Precision (share of flags that are fraud)")
ax.set_title("Precision-recall curves on unseen scam operations"); ax.legend(fontsize=7.5, loc="lower left")
savefig("14_precision_recall_curves")

summary = {
    "best_by_strategy": best[["model", "strategy", "C", "ratio", "k", "cv_pr_auc"]].round(4).to_dict("records"),
    "test": test_tbl[cols].round(4).to_dict("records"),
    "outer_folds_linear_svm": {s: {m: round(float(folds[folds.strategy == s][m].mean()), 4)
                                   for m in ["pr_auc", "top5_recall", "top5_precision"]}
                               for s in folds.strategy.unique()},
}
(RES_DIR / "smote_summary.json").write_text(json.dumps(summary, indent=2, default=str))
log("all done")
