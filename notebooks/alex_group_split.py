# %% [markdown]
# # Scam-ring network & group-aware evaluation
# **INSY 669/670 — Group Project · experiment notebook (Alex)**
#
# This notebook fixes the known issue in `docs/PROJECT_STATUS.md` (section 4): the same scam operations post many
# times, so a random train/test split puts near-copies of a posting on both sides and rewards the model for
# recognising company names. It does three things:
#
# 1. **Network analysis.** Link postings that share a company profile, a (near-)identical description, an email
#    or a phone number. Each connected group is one *operation*. Fraudulent operations are *scam rings*.
# 2. **Group-aware evaluation.** Re-run Experiment 1 and Experiment 2 with every operation kept entirely in
#    training or entirely in testing (`StratifiedGroupKFold`), and compare with the original random split.
# 3. **Memorisation check.** Which top "fraud words" are really one company's name, and does dropping
#    words used by only one or two operations change performance?
#
# Preprocessing, features, models and grids are **copied unchanged** from `fraud_job_postings_analysis.py`,
# so the only thing that differs between the two splits is how postings are divided.
#
# Run from the repo root or from `notebooks/`. Extra dependency: `networkx` (added to `requirements.txt`).
# Runtime: about 25–40 min on a laptop (both splits run the full grid search).

# %% [markdown]
# ## 1. Setup (same as main notebook)

# %%
import re
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from sklearn.model_selection import (train_test_split, StratifiedKFold, StratifiedGroupKFold, GridSearchCV,
                                     cross_validate)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path.cwd().parent
RANDOM_STATE = 42
DATA_PATH = ROOT / "data/fake_job_postings.csv"
FIG_DIR = ROOT / "figures";  FIG_DIR.mkdir(exist_ok=True)
RES_DIR = ROOT / "results";  RES_DIR.mkdir(exist_ok=True)
REVIEW_BUDGET = 0.05
N_JOBS = -1

FRAUD_C, REAL_C, GREY_C = "#c0392b", "#2c7fb8", "#9e9e9e"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.show()

display_fn = globals().get("display", print)

# %% [markdown]
# ## 2. Data & preprocessing (copied unchanged from the main notebook)

# %%
df = pd.read_csv(DATA_PATH)
print(f"Rows: {len(df):,}   Fraudulent: {int(df['fraudulent'].sum()):,} ({df['fraudulent'].mean():.1%})")

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education", "industry", "function", "country"]
BIN_COLS = ["telecommuting", "has_company_logo", "has_questions"]
MISSING_FIELDS = ["company_profile", "requirements", "benefits", "department", "salary_range",
                  "industry", "function", "required_education", "required_experience", "employment_type"]
PLACEHOLDERS = {"URL": " urltoken ", "EMAIL": " emailtoken ", "PHONE": " phonetoken "}

def clean_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    for key, tok in PLACEHOLDERS.items():
        s = re.sub(rf"#{key}_[^#\s]*#", tok, s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9$€£%\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

data = df.copy()
for col in TEXT_FIELDS:
    data[f"{col}_clean"] = data[col].apply(clean_text)
data["text_all"] = data[[f"{c}_clean" for c in TEXT_FIELDS]].agg(" ".join, axis=1)

data["country"] = data["location"].fillna("").str.split(",").str[0].str.strip().replace("", np.nan)
data["has_salary"] = data["salary_range"].notna().astype(int)
for col in MISSING_FIELDS:
    data[f"missing_{col}"] = data[col].isna().astype(int)
for col in CAT_COLS:
    data[col] = data[col].fillna("Missing").astype(str)
META_NUM_COLS = BIN_COLS + ["has_salary"] + [f"missing_{c}" for c in MISSING_FIELDS]

for col in ["company_profile", "description", "requirements", "benefits"]:
    data[f"len_{col}"] = np.log1p(data[f"{col}_clean"].str.split().str.len())
raw_all = df[TEXT_FIELDS].fillna("").agg(" ".join, axis=1)
for key in PLACEHOLDERS:
    data[f"n_{key.lower()}"] = raw_all.str.count(rf"#{key}_")
data["n_caps_words"] = raw_all.str.count(r"\b[A-Z]{3,}\b")
data["n_money_symbols"] = raw_all.str.count(r"[$€£]")
TEXT_STAT_COLS = [f"len_{c}" for c in ["company_profile", "description", "requirements", "benefits"]] + \
                 [f"n_{k.lower()}" for k in PLACEHOLDERS] + ["n_caps_words", "n_money_symbols"]

y = data["fraudulent"].astype(int).values
FEATURE_COLS = ["text_all"] + CAT_COLS + META_NUM_COLS + TEXT_STAT_COLS
base = y.mean()

# %% [markdown]
# ## 3. Network analysis: which postings come from the same operation?
#
# **Nodes** are postings. Two postings get an **edge** if they share any of:
#
# | Link type | Rule |
# |---|---|
# | Company profile | identical non-empty company profile (after lower-casing and whitespace clean-up) |
# | Description | identical description, or TF-IDF cosine similarity ≥ 0.9 (only descriptions with ≥ 20 words) |
# | Email | the same hashed `#EMAIL_…#` placeholder anywhere in the text |
# | Phone | the same hashed `#PHONE_…#` placeholder anywhere in the text |
#
# EMSCAD replaces each email/phone with a hash of the real value, so the same hash means the same contact detail.
# URLs are **not** used: a few URL hashes (likely generic links) appear in 500+ postings across many companies and
# merge a third of the dataset into one component.
#
# Each **connected component** of this graph is treated as one operation. These components are the groups for the
# group-aware split in section 4.

# %%
def norm_space(s):
    return re.sub(r"\s+", " ", s.lower()).strip() if isinstance(s, str) else ""

profile_key = df["company_profile"].apply(norm_space)
desc_key = df["description"].apply(norm_space)
desc_ok = desc_key.str.split().str.len().fillna(0).values >= 20
contact = {k: raw_all.apply(lambda s, k=k: sorted(set(re.findall(rf"#{k}_([0-9a-f]+)#", s))))
           for k in ["EMAIL", "PHONE"]}

edges = []   # (i, j, link type); star edges inside each shared-key bucket are enough for connectivity

def add_bucket_edges(keys_per_row, link):
    buckets = {}
    for i, keys in enumerate(keys_per_row):
        for k in keys:
            buckets.setdefault(k, []).append(i)
    for idx in buckets.values():
        edges.extend((idx[0], j, link) for j in idx[1:])

add_bucket_edges([[p] if p else [] for p in profile_key], "company profile")
add_bucket_edges([[d] if ok else [] for d, ok in zip(desc_key, desc_ok)], "description")
add_bucket_edges(contact["EMAIL"], "email")
add_bucket_edges(contact["PHONE"], "phone")

# near-duplicate descriptions (cosine >= 0.9)
X_desc = TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(desc_key)
nn = NearestNeighbors(radius=0.1, metric="cosine", algorithm="brute", n_jobs=N_JOBS).fit(X_desc)
G_near = nn.radius_neighbors_graph(X_desc, mode="connectivity").tocoo()
edges.extend((i, j, "description") for i, j in zip(G_near.row, G_near.col)
             if i < j and desc_ok[i] and desc_ok[j])

edge_df = pd.DataFrame(edges, columns=["i", "j", "link"]).drop_duplicates(["i", "j"])
n = len(df)
A = csr_matrix((np.ones(len(edge_df)), (edge_df["i"], edge_df["j"])), shape=(n, n))
_, group = connected_components(A, directed=False)
data["operation"] = group

ops = data.groupby("operation").agg(postings=("fraudulent", "size"), fraud_rate=("fraudulent", "mean"))
multi = ops[ops["postings"] > 1]
op_size = data["operation"].map(ops["postings"])
fraud_in_multi = ((op_size > 1) & (data["fraudulent"] == 1)).sum()
legit_in_multi = ((op_size > 1) & (data["fraudulent"] == 0)).sum()
mixed = multi[(multi["fraud_rate"] > 0) & (multi["fraud_rate"] < 1)]
rings = multi[multi["fraud_rate"] == 1]

net_stats = {
    "edges": int(len(edge_df)),
    "edges_by_link": edge_df["link"].value_counts().to_dict(),
    "operations": int(len(ops)),
    "multi_posting_operations": int(len(multi)),
    "largest_operation": int(ops["postings"].max()),
    "scam_rings (all-fraud operations with 2+ postings)": int(len(rings)),
    "fraud_postings_in_repeat_operations": int(fraud_in_multi),
    "share_of_fraud_in_repeat_operations": round(fraud_in_multi / y.sum(), 3),
    "share_of_legit_in_repeat_operations": round(legit_in_multi / (y == 0).sum(), 3),
    "mixed_operations (fraud and legit)": int(len(mixed)),
    "postings_in_mixed_operations": int(mixed["postings"].sum()),
}
print(json.dumps(net_stats, indent=2))
print(f"Label purity: {len(multi) - len(mixed):,} of {len(multi):,} multi-posting operations are entirely "
      "fraudulent or entirely legitimate, so recognising the operation almost gives away the label.")

# %%
# Scam-ring table: the largest all-fraud operations
def ring_profile(g):
    links = edge_df[edge_df["i"].isin(g.index) | edge_df["j"].isin(g.index)]["link"].value_counts()
    return pd.Series({
        "postings": len(g),
        "linked by": ", ".join(links.index),
        "distinct titles": g["title"].nunique(),
        "example titles": " | ".join(g["title"].astype(str).value_counts().index[:3]),
        "top country": g["country"].mode().iloc[0] if g["country"].notna().any() else "",
        "% no logo": 1 - g["has_company_logo"].mean(),
        "% telecommute": g["telecommuting"].mean(),
        "% salary listed": g["has_salary"].mean(),
    })

ring_tbl = (data[data["operation"].isin(rings.index)].groupby("operation").apply(ring_profile)
            .sort_values("postings", ascending=False))
ring_tbl.to_csv(RES_DIR / "network_scam_rings.csv")
pd.set_option("display.max_colwidth", 80)
ring_tbl.head(12).round(2)

# %% [markdown]
# ## 4. Two evaluation protocols
#
# * **Random split** (original): stratified 80/20 `train_test_split`, 5-fold `StratifiedKFold` for tuning.
# * **Group split** (new): `StratifiedGroupKFold` with operations as groups. One of 5 folds is the test set
#   (≈20%), and tuning uses 5-fold `StratifiedGroupKFold` inside the training set. No operation appears on both
#   sides, in the test split or in any CV fold.

# %%
X_all = data[FEATURE_COLS]
groups = data["operation"].values

idx_tr_r, idx_te_r = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=RANDOM_STATE)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
idx_tr_g, idx_te_g = next(sgkf.split(X_all, y, groups))

SPLITS = {
    "random": dict(tr=idx_tr_r, te=idx_te_r, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                   groups=None),
    "group": dict(tr=idx_tr_g, te=idx_te_g, cv=StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE),
                  groups=groups[idx_tr_g]),
}
SEEN_SHARE = {}
for name, s in SPLITS.items():
    shared = len(set(groups[s["tr"]]) & set(groups[s["te"]]))
    seen_fraud = np.isin(groups[s["te"]], groups[s["tr"]]) & (y[s["te"]] == 1)
    print(f"{name:>6}: train {len(s['tr']):,} ({y[s['tr']].mean():.1%} fraud) · test {len(s['te']):,} "
          f"({y[s['te']].mean():.1%} fraud) · operations on both sides: {shared:,} · "
          f"test fraud from an operation seen in training: {seen_fraud.sum() / y[s['te']].sum():.0%}")
    SEEN_SHARE[name] = float(seen_fraud.sum() / y[s["te"]].sum())
net_stats["test_fraud_with_ring_in_training"] = {k: round(v, 3) for k, v in SEEN_SHARE.items()}

# %%
# Figure: (a) the 12 largest scam rings as a network, (b) how often a test fraud has a "sibling" in training
top_rings = ring_tbl.index[:12]
G = nx.Graph()
for _, e in edge_df[edge_df["i"].isin(data.index[data["operation"].isin(top_rings)])].iterrows():
    G.add_edge(int(e["i"]), int(e["j"]), link=e["link"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})
ax = axes[0]
link_colors = {"company profile": "#7f7f7f", "description": "#16a085", "email": "#e67e22", "phone": "#8e44ad"}
pos, cols = {}, 4
for k, op in enumerate(top_rings):
    nodes = data.index[data["operation"] == op]
    sub = G.subgraph(nodes)
    p = nx.spring_layout(sub, seed=RANDOM_STATE, k=0.6)
    cx, cy = (k % cols) * 3.0, -(k // cols) * 3.0
    pos.update({v: (cx + xy[0], cy + xy[1]) for v, xy in p.items()})
    ax.text(cx, cy + 1.35, f"{len(nodes)} postings", ha="center", fontsize=8)
for link, c in link_colors.items():
    es = [(u, v) for u, v, d in G.edges(data=True) if d["link"] == link]
    nx.draw_networkx_edges(G, pos, edgelist=es, edge_color=c, width=1, alpha=0.7, ax=ax, label=link)
nx.draw_networkx_nodes(G, pos, node_size=12, node_color=FRAUD_C, ax=ax)
ax.set_title("The 12 largest scam rings (each dot is a fraudulent posting)")
ax.legend(title="Edge = shared", loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8,
          frameon=False); ax.axis("off")

ax = axes[1]
seen = pd.Series(SEEN_SHARE).rename({"random": "Random split", "group": "Group split"}) * 100
ax.bar(seen.index, seen.values, color=[GREY_C, FRAUD_C], width=0.55)
for i, v in enumerate(seen.values):
    ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontweight="bold")
ax.set_ylim(0, 100); ax.set_ylabel("% of test-set fraud")
ax.set_title("Test fraud whose scam ring also\nappears in the training data")
savefig("11_network_scam_rings")


# %%
def recall_at_budget(y_true, score, budget=REVIEW_BUDGET):
    k = max(1, int(round(budget * len(score))))
    return y_true[np.argsort(-score)[:k]].sum() / y_true.sum()

def precision_at_budget(y_true, score, budget=REVIEW_BUDGET):
    k = max(1, int(round(budget * len(score))))
    return y_true[np.argsort(-score)[:k]].mean()

def evaluate(y_true, score):
    return {"PR-AUC": average_precision_score(y_true, score),
            "ROC-AUC": roc_auc_score(y_true, score),
            f"Recall@{REVIEW_BUDGET:.0%}": recall_at_budget(y_true, score),
            f"Precision@{REVIEW_BUDGET:.0%}": precision_at_budget(y_true, score)}

def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)

def make_features(kind="combined", ngram_range=(1, 2), nonneg=False, max_features=50_000, vocabulary=None):
    scaler = MinMaxScaler() if nonneg else StandardScaler()
    tfidf = TfidfVectorizer(ngram_range=ngram_range, min_df=3, max_df=0.9, sublinear_tf=True,
                            stop_words="english", max_features=max_features, vocabulary=vocabulary)
    text = [("tfidf", tfidf, "text_all"), ("text_stats", scaler, TEXT_STAT_COLS)]
    meta = [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20), CAT_COLS),
            ("flags", "passthrough", META_NUM_COLS)]
    parts = {"text": text, "meta": meta, "combined": text + meta}[kind]
    return ColumnTransformer(parts, sparse_threshold=1.0)

def tfidf_param(name):
    return f"features__tfidf__{name}"

SEARCHES = {
    "Logistic regression": (
        Pipeline([("features", make_features("combined")),
                  ("clf", LogisticRegression(max_iter=3000, solver="liblinear"))]),
        {tfidf_param("ngram_range"): [(1, 1), (1, 2)], "clf__C": [0.1, 1, 10],
         "clf__class_weight": [None, "balanced"]}),
    "Linear SVM": (
        Pipeline([("features", make_features("combined")), ("clf", LinearSVC(max_iter=5000))]),
        {"clf__C": [0.01, 0.1, 1], "clf__class_weight": [None, "balanced"]}),
    "Complement NB": (
        Pipeline([("features", make_features("combined", nonneg=True)), ("clf", ComplementNB())]),
        {"clf__alpha": [0.01, 0.1, 0.5, 1.0]}),
    "Random forest": (
        Pipeline([("features", make_features("combined", ngram_range=(1, 1), max_features=10_000)),
                  ("clf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=N_JOBS))]),
        {"clf__min_samples_leaf": [1, 3], "clf__class_weight": [None, "balanced_subsample"]}),
}

# %% [markdown]
# ## 5. Experiment 1 under both splits: text vs metadata vs combined

# %%
exp1_rows = []
for split, s in SPLITS.items():
    Xtr, Xte, ytr, yte = X_all.iloc[s["tr"]], X_all.iloc[s["te"]], y[s["tr"]], y[s["te"]]
    for kind in ["meta", "text", "combined"]:
        pipe = Pipeline([("features", make_features(kind)),
                         ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000,
                                                    solver="liblinear"))])
        cv = cross_validate(pipe, Xtr, ytr, groups=s["groups"], cv=s["cv"],
                            scoring=["average_precision", "roc_auc"], n_jobs=N_JOBS)
        pipe.fit(Xtr, ytr)
        exp1_rows.append({"split": split, "features": kind,
                          "CV PR-AUC": cv["test_average_precision"].mean(),
                          "CV PR-AUC sd": cv["test_average_precision"].std(),
                          **{f"Test {k}": v for k, v in evaluate(yte, get_scores(pipe, Xte)).items()}})
    print(f"Experiment 1 done: {split} split")
exp1 = pd.DataFrame(exp1_rows).set_index(["split", "features"])
exp1.to_csv(RES_DIR / "group_split_exp1.csv")
exp1.round(3)

# %% [markdown]
# ### 5b. How stable is this? Repeat Experiment 1 on all 5 outer folds
# One 20% test set can be lucky or unlucky, especially under the group split, where a few large scam rings decide
# much of the result. Here every fold takes a turn as the test set (same models, no tuning involved).

# %%
outer = {"random": StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
         "group": StratifiedGroupKFold(5, shuffle=True, random_state=RANDOM_STATE)}
fold_rows = []
for split, folds in outer.items():
    for f, (tr, te) in enumerate(folds.split(X_all, y, groups if split == "group" else None)):
        for kind in ["meta", "text", "combined"]:
            pipe = Pipeline([("features", make_features(kind)),
                             ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000,
                                                        solver="liblinear"))]).fit(X_all.iloc[tr], y[tr])
            fold_rows.append({"split": split, "fold": f, "features": kind,
                              **evaluate(y[te], get_scores(pipe, X_all.iloc[te]))})
    print(f"5-fold check done: {split} split")
folds_df = pd.DataFrame(fold_rows)
folds_df.to_csv(RES_DIR / "group_split_exp1_all_folds.csv", index=False)
exp1_stability = folds_df.groupby(["split", "features"])["PR-AUC"].agg(["mean", "std", "min", "max"])
exp1_stability.round(3)

# %% [markdown]
# ## 6. Experiment 2 under both splits: tuned model comparison
# Same four models and the same grids as the main notebook, optimising PR-AUC.

# %%
exp2_rows, fitted, test_scores = [], {}, {}
for split, s in SPLITS.items():
    Xtr, Xte, ytr, yte = X_all.iloc[s["tr"]], X_all.iloc[s["te"]], y[s["tr"]], y[s["te"]]
    for name, (pipe, grid) in SEARCHES.items():
        t0 = time.time()
        gs = GridSearchCV(clone(pipe), grid, scoring="average_precision", cv=s["cv"], n_jobs=N_JOBS, refit=True)
        gs.fit(Xtr, ytr, groups=s["groups"])
        fitted[(split, name)] = gs.best_estimator_
        sc = get_scores(gs.best_estimator_, Xte); test_scores[(split, name)] = sc
        exp2_rows.append({"split": split, "model": name,
                          "best params": {k.split("__")[-1]: v for k, v in gs.best_params_.items()},
                          "CV PR-AUC": gs.best_score_,
                          **{f"Test {k}": v for k, v in evaluate(yte, sc).items()},
                          "minutes": round((time.time() - t0) / 60, 1)})
        print(f"{split:>6} · {name:<20} CV PR-AUC={gs.best_score_:.3f}  "
              f"test PR-AUC={exp2_rows[-1]['Test PR-AUC']:.3f}  best={gs.best_params_}  ({time.time()-t0:.0f}s)")
exp2 = pd.DataFrame(exp2_rows).set_index(["split", "model"])
exp2.to_csv(RES_DIR / "group_split_exp2.csv")
exp2.drop(columns="best params").round(3)

# %%
# Side-by-side comparison of the two protocols (test set)
exp1_view = exp1["Test PR-AUC"].unstack(0).loc[["meta", "text", "combined"]] \
    .rename(index={"meta": "Metadata only", "text": "Text only", "combined": "Text + metadata"})
exp2_view = exp2["Test PR-AUC"].unstack(0).sort_values("group", ascending=False)
cmp = pd.concat({"Exp 1 (LR)": exp1_view, "Exp 2 (tuned)": exp2_view},
                names=["experiment", "setup"])[["random", "group"]]
cmp["drop"] = cmp["random"] - cmp["group"]
cmp.to_csv(RES_DIR / "random_vs_group_split.csv")
cmp.round(3)

# %%
BEST = {split: exp2.loc[split]["CV PR-AUC"].idxmax() for split in SPLITS}   # chosen on CV, never on test
print("Best model by CV:", BEST)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
labels = list(cmp.index.get_level_values(1))
xpos = np.arange(len(labels))
ax.bar(xpos - 0.2, cmp["random"], 0.4, color=GREY_C, label="Random split")
ax.bar(xpos + 0.2, cmp["group"], 0.4, color=FRAUD_C, label="Group split (no shared operations)")
for i, (r, g) in enumerate(zip(cmp["random"], cmp["group"])):
    ax.text(i - 0.2, r + 0.01, f"{r:.2f}", ha="center", fontsize=8)
    ax.text(i + 0.2, g + 0.01, f"{g:.2f}", ha="center", fontsize=8)
ax.axvline(2.5, color="black", lw=0.8, ls=":")
ax.text(1, 1.1, "Exp 1: same logistic regression", ha="center", fontsize=8, style="italic")
ax.text(4.5, 1.1, "Exp 2: tuned models", ha="center", fontsize=8, style="italic")
ax.set_xticks(xpos); ax.set_xticklabels(labels, rotation=30, ha="right")
ax.set_ylim(0, 1.18); ax.set_yticks(np.arange(0, 1.01, 0.2)); ax.set_ylabel("Test PR-AUC")
ax.set_title("Random split overstates performance")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False)

ax = axes[1]
for split, c, lab in [("random", GREY_C, "Random split"), ("group", FRAUD_C, "Group split")]:
    sc, yte = test_scores[(split, BEST[split])], y[SPLITS[split]["te"]]
    order = np.argsort(-sc)
    caught = np.cumsum(yte[order]) / yte.sum()
    reviewed = np.arange(1, len(yte) + 1) / len(yte)
    r5 = recall_at_budget(yte, sc)
    ax.plot(reviewed * 100, caught * 100, color=c, lw=2.2, label=f"{lab} ({BEST[split]}): top 5% → {r5:.1%}")
ax.plot([0, 100], [0, 100], color="black", ls="--", lw=0.8, label="Random review")
ax.axvline(REVIEW_BUDGET * 100, color="black", lw=0.6, ls=":")
ax.set_xlim(0, 40); ax.set_ylim(0, 102)
ax.set_xlabel("% of postings reviewed (highest risk first)"); ax.set_ylabel("% of fraud caught")
ax.set_title("Review budget vs fraud caught (test set)"); ax.legend(fontsize=8, loc="lower right")
savefig("12_random_vs_group_split")

# %%
budgets = [0.01, 0.02, 0.05, 0.10, 0.20]
budget_tbl = pd.DataFrame({
    "% of postings reviewed": [f"{b:.0%}" for b in budgets],
    **{f"{split}: % of fraud caught": [recall_at_budget(y[SPLITS[split]["te"]], test_scores[(split, BEST[split])], b)
                                       for b in budgets] for split in SPLITS},
    **{f"{split}: % of reviewed that are fraud": [precision_at_budget(y[SPLITS[split]["te"]],
                                                                      test_scores[(split, BEST[split])], b)
                                                  for b in budgets] for split in SPLITS},
})
budget_tbl.to_csv(RES_DIR / "group_split_review_budget.csv", index=False)
budget_tbl.round(3)

# %% [markdown]
# ## 7. Memorisation check: which "fraud words" belong to a single operation?
# For each of the top 20 fraud features of the tuned logistic regression (group split), count how many
# **different scam operations** in the training set use it. A feature used by one or two operations is
# effectively a company name or a copied template, not general fraud language.

# %%
lr_g = fitted[("group", "Logistic regression")]
feat = lr_g.named_steps["features"]
names = feat.get_feature_names_out()
coefs = lr_g.named_steps["clf"].coef_.ravel()
tr_g = SPLITS["group"]["tr"]
fraud_rows = tr_g[y[tr_g] == 1]
X_tfidf_fraud = feat.named_transformers_["tfidf"].transform(data.loc[fraud_rows, "text_all"])
tfidf_names = feat.named_transformers_["tfidf"].get_feature_names_out()
col_of = {f"tfidf__{t}": k for k, t in enumerate(tfidf_names)}
fraud_ops = groups[fraud_rows]

def operations_per_term(X_docs_terms, doc_groups):
    """Number of distinct groups whose documents contain each term (column)."""
    codes, uniq = pd.factorize(doc_groups)
    G_ind = csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(uniq), len(codes)))
    present = (G_ind @ (X_docs_terms > 0).astype(float)) > 0
    return np.asarray(present.sum(axis=0)).ravel()

ops_per_term_fraud = operations_per_term(X_tfidf_fraud, fraud_ops)

def n_operations(feature):
    k = col_of.get(feature)
    return np.nan if k is None else ops_per_term_fraud[k]   # NaN = metadata / statistic feature

top = pd.DataFrame({"feature": names, "coef": coefs}).nlargest(20, "coef")
top["fraud operations using it"] = top["feature"].apply(n_operations)
top["feature"] = top["feature"].str.replace("tfidf__", "").str.replace("flags__", "[meta] ") \
                               .str.replace("cat__", "[meta] ").str.replace("text_stats__", "[stat] ")
top["type"] = np.where(top["fraud operations using it"] <= 2, "single operation (company / template)",
                       np.where(top["fraud operations using it"].isna(), "metadata / statistic",
                                "general fraud language"))
top.to_csv(RES_DIR / "group_split_top_fraud_features.csv", index=False)
top.round(2)

# %% [markdown]
# ## 8. Experiment 3: drop words used by only one or two operations
# A simple guard against memorisation: keep only n-grams that appear in postings from **at least 3 different
# operations** in the training set (counted on training data only). We refit the tuned logistic regression and
# linear SVM with this vocabulary and score them on the same group-split test set.

# %%
s = SPLITS["group"]
Xtr, Xte, ytr, yte = X_all.iloc[s["tr"]], X_all.iloc[s["te"]], y[s["tr"]], y[s["te"]]
exp3_rows = []
for name in ["Logistic regression", "Linear SVM"]:
    best = fitted[("group", name)]
    vec = best.named_steps["features"].named_transformers_["tfidf"]
    Xv = vec.transform(Xtr["text_all"])
    n_ops = operations_per_term(Xv, groups[s["tr"]])
    vocab = [t for t, m in zip(vec.get_feature_names_out(), n_ops) if m >= 3]
    ngram = best.get_params()[tfidf_param("ngram_range")]
    robust = Pipeline([("features", make_features("combined", ngram_range=ngram, vocabulary=vocab)),
                       ("clf", clone(best.named_steps["clf"]))]).fit(Xtr, ytr)
    for label, model, size in [("all n-grams", best, Xv.shape[1]), ("n-grams in ≥3 operations", robust, len(vocab))]:
        exp3_rows.append({"model": name, "vocabulary": label, "n-grams": size,
                          **{f"Test {k}": v for k, v in evaluate(yte, get_scores(model, Xte)).items()}})
exp3 = pd.DataFrame(exp3_rows).set_index(["model", "vocabulary"])
exp3.to_csv(RES_DIR / "group_split_exp3_robust_vocab.csv")
exp3.round(3)

# %% [markdown]
# ## 9. Summary for the report and slides

# %%
summary = {
    "network": net_stats,
    "test_set_size": {split: int(len(s["te"])) for split, s in SPLITS.items()},
    "exp1_test_pr_auc": {split: exp1.loc[split, "Test PR-AUC"].round(3).to_dict() for split in SPLITS},
    "exp1_pr_auc_5_outer_folds": {f"{a}/{b}": {k: round(float(v), 3) for k, v in r.items()}
                                  for (a, b), r in exp1_stability.iterrows()},
    "exp2_test_pr_auc": {split: exp2.loc[split, "Test PR-AUC"].round(3).to_dict() for split in SPLITS},
    "best_model_by_cv": BEST,
    "best_model_test": {split: {k.replace("Test ", ""): round(float(exp2.loc[(split, BEST[split]), k]), 3)
                                for k in exp2.columns if k.startswith("Test ")} for split in SPLITS},
    "best_params_group_split": {m: {k: str(v) for k, v in exp2.loc[("group", m), "best params"].items()}
                                for m in SEARCHES},
    "review_budget_recall": {split: {f"{b:.0%}": round(float(v), 3) for b, v in
                                     zip(budgets, budget_tbl[f"{split}: % of fraud caught"])} for split in SPLITS},
    "exp3_test_pr_auc": exp3["Test PR-AUC"].round(3).unstack().to_dict(orient="index"),
    "top_fraud_features_group_split": top[["feature", "fraud operations using it", "type"]]
                                       .head(10).to_dict(orient="records"),
}
(RES_DIR / "group_split_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
