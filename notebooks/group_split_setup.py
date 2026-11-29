# Setup, preprocessing, operation grouping and group-aware split, copied verbatim from notebooks/alex_group_split.py
# (plotting cells removed). Imported by extra_experiments.py and risk_tiers_group_split.py.
import re
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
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
N_JOBS = 2

FRAUD_C, REAL_C, GREY_C = "#c0392b", "#2c7fb8", "#9e9e9e"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})

def savefig(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight"); plt.close()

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
