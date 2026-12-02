# Extra experiments (task #4): character n-grams and TF-IDF per text field.
# Run from the repo root:  python notebooks/extra_experiments.py tune
#                          python notebooks/extra_experiments.py folds "Word TF-IDF (baseline)|Per-field word TF-IDF|Char n-grams (3-5)|Word + char (3-5)" "Linear SVM"
#                          python notebooks/extra_experiments.py fields "Linear SVM" '{"C": 1, "class_weight": "balanced"}'
# Runtime on a 2-core machine: tune ~90 min (character n-grams are slow), folds ~25 min, fields ~10 min.
# Same data, preprocessing, scam-operation groups and group-aware split as notebooks/alex_group_split.py.
# Tuning: 5-fold StratifiedGroupKFold inside the training set, scored on PR-AUC (identical to Experiment 2).
# The held-out test fold (fold 0) is touched once per feature set, after tuning.
import sys, io, contextlib, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):
    from group_split_setup import *
from joblib import Parallel, delayed

OUT = RES_DIR
FIELD_COLS = [f"{c}_clean" for c in TEXT_FIELDS]
XX = data[FEATURE_COLS + FIELD_COLS]
G = SPLITS["group"]
tr, te = G["tr"], G["te"]
LOG = open(OUT / "run_log.txt", "a")
def log(*a):
    msg = " ".join(str(x) for x in a); print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()

WORD_KW = dict(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, stop_words="english", max_features=50_000)

def build(word="merged", char=None, drop_fields=(), only_fields=None):
    parts = []
    if word == "merged":
        parts.append(("tfidf", TfidfVectorizer(**WORD_KW), "text_all"))
    elif word == "perfield":
        for f in TEXT_FIELDS:
            if f in drop_fields or (only_fields is not None and f not in only_fields):
                continue
            parts.append((f"tfidf_{f}", TfidfVectorizer(**WORD_KW), f"{f}_clean"))
    if char is not None:
        parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=char, min_df=5, max_df=0.9,
                                              sublinear_tf=True, dtype=np.float32), "text_all"))
    parts += [("text_stats", StandardScaler(), TEXT_STAT_COLS),
              ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT_COLS),
              ("flags", "passthrough", META_NUM_COLS)]
    return ColumnTransformer(parts, sparse_threshold=1.0)

def model_grid():
    g = []
    for C in [0.01, 0.1, 1]:
        for cw in [None, "balanced"]:
            g.append(("Linear SVM", dict(C=C, class_weight=cw), lambda C=C, cw=cw: LinearSVC(C=C, class_weight=cw, max_iter=5000)))
    for C in [0.1, 1, 10]:
        for cw in [None, "balanced"]:
            g.append(("Logistic regression", dict(C=C, class_weight=cw),
                      lambda C=C, cw=cw: LogisticRegression(C=C, class_weight=cw, max_iter=3000, solver="liblinear")))
    return g
GRID = model_grid()

def score(clf, X):
    return clf.decision_function(X)

def inner_fold(spec, i_tr, i_va):
    ft = build(**spec).fit(XX.iloc[i_tr], y[i_tr])
    Xa, Xb = ft.transform(XX.iloc[i_tr]), ft.transform(XX.iloc[i_va])
    out = []
    for m, params, mk in GRID:
        clf = mk().fit(Xa, y[i_tr])
        out.append(average_precision_score(y[i_va], score(clf, Xb)))
    return out

def tune_and_test(name, spec):
    t = time.time()
    folds = [(tr[a], tr[b]) for a, b in G["cv"].split(XX.iloc[tr], y[tr], groups[tr])]
    res = Parallel(n_jobs=2)(delayed(inner_fold)(spec, a, b) for a, b in folds)
    cv = np.array(res).mean(axis=0); cv_sd = np.array(res).std(axis=0)
    ft = build(**spec).fit(XX.iloc[tr], y[tr])
    Xa, Xb = ft.transform(XX.iloc[tr]), ft.transform(XX.iloc[te])
    rows = []
    for model in ["Linear SVM", "Logistic regression"]:
        idx = [k for k, g in enumerate(GRID) if g[0] == model]
        k = max(idx, key=lambda j: cv[j])
        clf = GRID[k][2]().fit(Xa, y[tr]); sc = score(clf, Xb)
        ev = evaluate(y[te], sc)
        rows.append(dict(features=name, model=model, best_params=json.dumps(GRID[k][1]), n_features=Xa.shape[1],
                         **{"CV PR-AUC": cv[k], "CV PR-AUC sd": cv_sd[k]}, **{f"Test {a}": b for a, b in ev.items()}))
        log(f"  {name:28} {model:20} {GRID[k][1]}  CV {cv[k]:.3f}  test PR-AUC {ev['PR-AUC']:.3f}  R@5% {ev['Recall@5%']:.3f}")
    log(f"  ({(time.time()-t)/60:.1f} min, {Xa.shape[1]:,} features)")
    return rows

def outer_folds(name, spec, model, params):
    """Fixed config on all 5 outer group folds (same folds as Alex's Experiment 1 stability check)."""
    mk = (lambda: LinearSVC(max_iter=5000, **params)) if model == "Linear SVM" else \
         (lambda: LogisticRegression(max_iter=3000, solver="liblinear", **params))
    def one(k, a, b):
        ft = build(**spec).fit(XX.iloc[a], y[a])
        clf = mk().fit(ft.transform(XX.iloc[a]), y[a])
        ev = evaluate(y[b], score(clf, ft.transform(XX.iloc[b])))
        return dict(features=name, model=model, fold=k, **ev)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return Parallel(n_jobs=2, backend="threading")(delayed(one)(k, a, b) for k, (a, b) in enumerate(outer.split(XX, y, groups)))

if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "tune":
        rows = []
        def run(name, spec):
            global rows
            log(f"[tune] {name}")
            rows += tune_and_test(name, spec)
            pd.DataFrame(rows).to_csv(OUT / "extra_exp_tuned.csv", index=False)
        run("Word TF-IDF (baseline)", dict(word="merged"))
        run("Per-field word TF-IDF", dict(word="perfield"))
        run("Char n-grams (3-5)", dict(word=None, char=(3, 5)))
        run("Char n-grams (2-4)", dict(word=None, char=(2, 4)))
        # pick the char range by CV PR-AUC only (never the test fold)
        df_ = pd.DataFrame(rows); ch = df_[df_.features.str.startswith("Char")].groupby("features")["CV PR-AUC"].max()
        best = (3, 5) if ch["Char n-grams (3-5)"] >= ch["Char n-grams (2-4)"] else (2, 4)
        tag = f"{best[0]}-{best[1]}"; log(f"[tune] char range chosen by CV: {tag}")
        run(f"Word + char ({tag})", dict(word="merged", char=best))
        # Per-field word + char was not run: neither per-field TF-IDF nor char n-grams beat the baseline on their own.
    elif stage == "folds":
        tuned = pd.read_csv(OUT / "extra_exp_tuned.csv")
        SPEC = {"Word TF-IDF (baseline)": dict(word="merged"), "Char n-grams (3-5)": dict(word=None, char=(3, 5)),
                "Char n-grams (2-4)": dict(word=None, char=(2, 4)), "Word + char (3-5)": dict(word="merged", char=(3, 5)),
                "Word + char (2-4)": dict(word="merged", char=(2, 4)), "Per-field word TF-IDF": dict(word="perfield"),
                "Per-field word + char (3-5)": dict(word="perfield", char=(3, 5)), "Per-field word + char (2-4)": dict(word="perfield", char=(2, 4))}
        wanted = sys.argv[2].split("|")
        rows = []
        out_path = OUT / "extra_exp_outer_folds.csv"
        if out_path.exists():
            rows = pd.read_csv(out_path).to_dict("records")
        models = sys.argv[3].split("|") if len(sys.argv) > 3 else ["Linear SVM", "Logistic regression"]
        for name in wanted:
            for model in models:
                r = tuned[(tuned.features == name) & (tuned.model == model)].iloc[0]
                params = json.loads(r.best_params)
                t = time.time()
                res = outer_folds(name, SPEC[name], model, params)
                rows = [x for x in rows if not (x["features"] == name and x["model"] == model)] + res
                pd.DataFrame(rows).to_csv(out_path, index=False)
                pr = [x["PR-AUC"] for x in res]
                log(f"[folds] {name:28} {model:20} mean {np.mean(pr):.3f} sd {np.std(pr):.3f}  {np.round(pr, 3)}  ({(time.time()-t)/60:.1f} min)")
    elif stage == "fields":
        # Which text field matters? Drop one field at a time from the per-field model (fixed config), 5 outer folds.
        model, params = sys.argv[2], json.loads(sys.argv[3])
        rows = []
        for f in [None] + TEXT_FIELDS:
            spec = dict(word="perfield", drop_fields=() if f is None else (f,))
            name = "All fields" if f is None else f"Drop {f}"
            res = outer_folds(name, spec, model, params)
            rows += res
            pd.DataFrame(rows).to_csv(OUT / "extra_exp_field_ablation.csv", index=False)
            log(f"[fields] {name:24} mean PR-AUC {np.mean([x['PR-AUC'] for x in res]):.3f}  {np.round([x['PR-AUC'] for x in res], 3)}")
