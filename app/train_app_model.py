"""Train the model behind the Gradio app and build the known-scam-ring index.

Run from the repo root (about 5 minutes on 2 cores):  python app/train_app_model.py
Writes app/model.joblib.

* Model: tuned logistic regression (C=10, class_weight=balanced, 1-2-word TF-IDF + metadata), the project's
  interpretable model (test PR-AUC 0.66 on unseen operations, 0.02 behind the SVM). Chosen for the app because every
  score can be explained word by word, and it gives probabilities.
* Deployed model is refitted on all 17,880 postings.
* Risk score 0-100 = percentile of the posting's score among OUT-OF-FOLD scores of all postings (5-fold group CV),
  so the scale reflects how the model behaves on operations it has not seen. Tiers use the same cut-offs as the
  project: High = top 5%, Medium = next 15%, Low = bottom 80%.
* Ring index: company profiles, contact identifiers and descriptions of the 73 known scam rings (all-fraud operations
  with 2+ postings), for layer 1 of the recommendation (match known rings instantly).
"""
import sys, io, contextlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "notebooks")); sys.path.insert(0, str(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    import group_split_setup as S
import features as F
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score

t0 = time.time()
raw, y, groups = S.df, S.y, S.data["operation"].values

# 1. the app's feature code must reproduce the notebooks' features exactly
X_app = F.prepare(raw)
for c in F.FEATURE_COLS:
    a, b = X_app[c], S.data[c]
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        same = np.allclose(a.astype(float), b.astype(float))
    else:
        same = (a.astype(str).values == b.astype(str).values).all()
    assert same, f"feature mismatch in {c}"
print("feature check passed: app preprocessing == notebook preprocessing")

def make_model():
    return Pipeline([("features", S.make_features("combined", ngram_range=(1, 2))),
                     ("clf", LogisticRegression(C=10, class_weight="balanced", max_iter=3000, solver="liblinear"))])

# 2. out-of-fold scores (5-fold group CV) -> reference distribution for the 0-100 scale
oof = np.zeros(len(y))
for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=S.RANDOM_STATE).split(X_app, y, groups):
    oof[b] = make_model().fit(X_app.iloc[a], y[a]).predict_proba(X_app.iloc[b])[:, 1]
print(f"out-of-fold PR-AUC (all 5 group folds pooled): {average_precision_score(y, oof):.3f}")

# 3. final model on all postings
model = make_model().fit(X_app, y)
names = model.named_steps["features"].get_feature_names_out()
coefs = model.named_steps["clf"].coef_.ravel()

# 4. known scam rings
op = pd.Series(groups)
sizes = op.map(op.value_counts())
fraud_rate = pd.Series(y).groupby(op).transform("mean")
in_ring = ((sizes >= 2) & (fraud_rate == 1)).values
ring_rows = raw[in_ring].copy()
ring_rows["operation"] = groups[in_ring]
ring_label = (ring_rows.groupby("operation")["title"].agg(lambda t: t.astype(str).value_counts().index[0]))
ring_size = ring_rows["operation"].value_counts()
profile_map = {F.norm_space(p): o for p, o in zip(ring_rows["company_profile"], ring_rows["operation"]) if F.norm_space(p)}
contact_map = {}
for _, r in ring_rows.iterrows():
    for cid in F.contacts(" ".join(str(r[c]) for c in F.TEXT_FIELDS)):
        contact_map[cid] = r["operation"]
desc_vec = TfidfVectorizer(min_df=1, sublinear_tf=True).fit(raw["description"].apply(F.norm_space))
desc_ok = ring_rows["description"].apply(F.norm_space).str.split().str.len().fillna(0) >= 20
ring_desc = desc_vec.transform(ring_rows.loc[desc_ok, "description"].apply(F.norm_space))

bundle = dict(
    model=model, feature_names=names, coefs=coefs, intercept=float(model.named_steps["clf"].intercept_[0]),
    reference_scores=np.sort(oof), cutoffs={"medium": float(np.percentile(oof, 80)), "high": float(np.percentile(oof, 95))},
    rings=dict(profile_map=profile_map, contact_map=contact_map, desc_vectorizer=desc_vec, desc_matrix=ring_desc,
               desc_ops=ring_rows.loc[desc_ok, "operation"].values,
               label={int(k): v for k, v in ring_label.items()}, size={int(k): int(v) for k, v in ring_size.items()}),
    info=dict(trained_on=len(y), fraud=int(y.sum()), rings=int(ring_label.size), oof_pr_auc=float(average_precision_score(y, oof))),
)
joblib.dump(bundle, HERE / "model.joblib", compress=3)
print(f"saved app/model.joblib ({(HERE / 'model.joblib').stat().st_size / 1e6:.1f} MB) · "
      f"{ring_label.size} rings · {(time.time() - t0) / 60:.1f} min")

# 5. example postings for the app's demo buttons. The deployed model is trained on all postings, so these are not
#    unseen; the honest unseen-operation results are the ones in the notebooks.
te = S.SPLITS["group"]["te"]
test_raw = raw.iloc[te].assign(operation=groups[te], fraudulent=y[te])
picks = pd.concat([
    test_raw[(test_raw.fraudulent == 1) & test_raw.title.str.contains("Data Entry|Payroll|Typist|Cash", case=False, na=False)].head(1),
    test_raw[(test_raw.fraudulent == 1) & ~test_raw.title.str.contains("Data Entry|Payroll|Typist|Cash", case=False, na=False)].head(1),
    test_raw[(test_raw.fraudulent == 0) & test_raw.has_company_logo.eq(1)].head(2),
])
picks[F.RAW_COLS + ["fraudulent"]].to_csv(HERE / "examples.csv", index=False)
print("saved app/examples.csv")
