# Risk tiers on the group split (task #4, tier thresholds).
# Run from the repo root:
#   python notebooks/risk_tiers_group_split.py '{"word": "merged"}' "Linear SVM" '{"C": 1, "class_weight": "balanced"}' "Linear SVM, word TF-IDF + metadata"
# Tier cut-offs must be fixed BEFORE new postings arrive, so they are set from training data only:
#   A) original method from the main notebook: percentile of the model's own (in-sample) training scores
#   B) out-of-fold method: percentile of cross-validated training scores (5-fold group CV inside training),
#      which behave like scores on unseen operations.
# Tiers: Low = below the 80th percentile, Medium = 80th-95th, High = above the 95th (same cut-offs as the main notebook).
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extra_experiments import *

SPEC = json.loads(sys.argv[1]); MODEL = sys.argv[2]; PARAMS = json.loads(sys.argv[3]); LABEL = sys.argv[4]
mk = (lambda: LinearSVC(max_iter=5000, **PARAMS)) if MODEL == "Linear SVM" else \
     (lambda: LogisticRegression(max_iter=3000, solver="liblinear", **PARAMS))
CUTS = [80, 95]
TIERS = ["Low (publish)", "Medium (spot-check)", "High (hold for review)"]

def fit_score(a, b):
    ft = build(**SPEC).fit(XX.iloc[a], y[a])
    clf = mk().fit(ft.transform(XX.iloc[a]), y[a])
    return score(clf, ft.transform(XX.iloc[a])), score(clf, ft.transform(XX.iloc[b]))

def oof_scores(a):
    inner = StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(a))
    for i, j in inner.split(XX.iloc[a], y[a], groups[a]):
        oof[j] = fit_score(a[i], a[j])[1]
    return oof

def tier_table(test_scores, y_te, ref_scores):
    th = np.percentile(ref_scores, CUTS)
    tier = np.digitize(test_scores, th)          # 0 low, 1 medium, 2 high
    rows = []
    for k, name in enumerate(TIERS):
        m = tier == k
        rows.append(dict(tier=name, postings=int(m.sum()), share_of_postings=m.mean(),
                         fraud_rate=y_te[m].mean() if m.any() else np.nan,
                         fraud_caught=int(y_te[m].sum()), share_of_all_fraud=y_te[m].sum() / y_te.sum()))
    return rows, th

def one_fold(k, a, b):
    train_in, test_sc = fit_score(a, b)
    oof = oof_scores(a)
    out = []
    for method, ref in [("A: in-sample training percentiles (original)", train_in), ("B: out-of-fold percentiles", oof)]:
        rows, th = tier_table(test_sc, y[b], ref)
        out += [dict(fold=k, method=method, **r) for r in rows]
    # threshold options for the High tier (method B)
    opts = []
    for p in [90, 95, 97.5, 99]:
        hi = test_sc > np.percentile(oof, p)
        opts.append(dict(fold=k, high_cutoff_percentile=p, share_flagged=hi.mean(),
                         precision=y[b][hi].mean() if hi.any() else np.nan, recall=y[b][hi].sum() / y[b].sum()))
    return out, opts

outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
res = Parallel(n_jobs=2, backend="threading")(delayed(one_fold)(k, a, b) for k, (a, b) in enumerate(outer.split(XX, y, groups)))
tiers = pd.DataFrame([r for o, _ in res for r in o]); opts = pd.DataFrame([r for _, o in res for r in o])
tiers.insert(0, "model", LABEL); opts.insert(0, "model", LABEL)
tiers.to_csv(OUT / "group_split_risk_tiers_all_folds.csv", index=False)
opts.to_csv(OUT / "group_split_high_tier_options.csv", index=False)

pd.set_option("display.width", 200)
print("\nFold 0 (the test fold used on the slides):")
print(tiers[tiers.fold == 0].drop(columns=["model", "fold"]).round(3).to_string(index=False))
print("\nAverage over 5 folds:")
summ = tiers.groupby(["method", "tier"], sort=False)[["share_of_postings", "fraud_rate", "share_of_all_fraud"]].agg(["mean", "min", "max"]).round(3)
print(summ.to_string())
summ.to_csv(OUT / "group_split_risk_tiers_summary.csv")
print("\nHigh-tier cut-off options (method B), mean over folds:")
print(opts.groupby("high_cutoff_percentile")[["share_flagged", "precision", "recall"]].agg(["mean", "min", "max"]).round(3).to_string())
