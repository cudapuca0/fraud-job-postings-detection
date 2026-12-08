# Job posting fraud checker (Gradio app)

A small web interface for the project's classifier, following the two-layer recommendation:

1. **Known-ring check:** does the posting share a company profile, an email or phone number, or a near-identical
   description (≥ 90% similar) with one of the 73 known scam rings?
2. **Risk score 0–100 and tier:** High (riskiest 5%, hold for review), Medium (next 15%, spot-check),
   Low (bottom 80%, publish), plus the words and fields that pushed the score up or down.

It is decision support only: a moderator makes the final call.

## Run it

From the repo root, with `data/fake_job_postings.csv` in place:

```bash
pip install -r requirements.txt gradio joblib
python app/train_app_model.py   # once: builds app/model.joblib and app/examples.csv (about 5 minutes)
python app/app.py               # opens http://127.0.0.1:7860
python app/app.py --share       # same, plus a temporary public link (useful in class)
```

## How it works

| Part | Detail |
|---|---|
| Model | Tuned logistic regression (C = 10, balanced class weights, 1–2-word TF-IDF + metadata). Chosen over the SVM (0.68 vs 0.66 PR-AUC on unseen operations) because each score can be explained word by word |
| Training | Refitted on all 17,880 postings for deployment |
| 0–100 scale | Percentile of the posting's fraud probability among out-of-fold scores of all postings (5-fold group CV), so the scale reflects behaviour on unseen operations |
| Tiers | Same cut-offs as the report: 95th and 80th percentiles of those out-of-fold scores |
| Ring index | Company profiles, contact identifiers and descriptions of the 73 all-fraud operations with 2+ postings |
| Consistency check | `train_app_model.py` asserts that the app's preprocessing (`features.py`) produces exactly the same features as the notebooks on the full dataset |

## Limits

* EMSCAD replaces real emails and phone numbers with hashes, so contact matching works on the dataset's postings and on
  real addresses typed in later, but the stored rings only contain hashed contacts.
* Trained on 2012–2014 postings from one platform; a real deployment would retrain on the platform's own recent data.
