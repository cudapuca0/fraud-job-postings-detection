# Extra experiments: character n-grams, TF-IDF per field, risk tiers

All experiments use the **group split** from `notebooks/alex_group_split.py`: the same preprocessing, the same
scam-operation groups (73 rings), and the same test fold (fold 0: 3,576 postings, 173 fraudulent). No scam operation
appears in both training and test.

- **Tuning:** 5-fold `StratifiedGroupKFold` inside the training set, scored on PR-AUC. The test fold is used once per
  feature set, after tuning. Grids: linear SVM C ∈ {0.01, 0.1, 1}, logistic regression C ∈ {0.1, 1, 10}, each with
  and without balanced class weights.
- **Stability:** each feature set's tuned SVM is re-run on all 5 outer folds. These are the same folds as Alex's
  Experiment 1 check, so the comparisons below are fold by fold.
- **Reproducibility check:** the harness reproduces Alex's baseline exactly (SVM CV 0.576 / test 0.682; logistic
  regression test 0.660; Experiment 1 combined 0.6015).

Code: `notebooks/extra_experiments.py`, `notebooks/risk_tiers_group_split.py`, `notebooks/group_split_setup.py`.
Results: `results/extra_exp_*.csv`, `results/per_field_top_fraud_terms.csv`, `results/group_split_risk_tiers_*.csv`,
`results/group_split_high_tier_options.csv`.

## 1. Character n-grams and per-field TF-IDF

Each feature set below also includes the same metadata and text statistics as the baseline.

| Feature set (linear SVM) | CV PR-AUC | Test PR-AUC (fold 0) | 5-fold mean PR-AUC (range) | Beats baseline in |
|---|---|---|---|---|
| **Word TF-IDF, one merged text (baseline)** | **0.576** | **0.682** | **0.634** (0.42–0.82) | – |
| Word TF-IDF + char n-grams (3–5) | 0.576 | 0.679 | 0.622 (0.42–0.81) | 0 of 5 folds |
| Word TF-IDF per field (5 separate vectorizers) | 0.575 | 0.667 | 0.612 (0.37–0.81) | 0 of 5 folds |
| Char n-grams only (3–5) | 0.534 | 0.656 | 0.578 (0.39–0.79) | 0 of 5 folds |
| Char n-grams only (2–4) | 0.527 | 0.657 | – | – |

- **Character n-grams** (`char_wb`, TF-IDF, 3–5 characters; range chosen over 2–4 by CV):
  - Alone, they are clearly weaker than words.
  - Added to words, they change nothing: the CV score is identical, and the 5-fold mean is 0.012 lower.
  - The text is clean and consistently spelled, so sub-word features add no new signal.
- **TF-IDF per field:**
  - Separate vocabularies for title, company profile, description, requirements and benefits lowered the 5-fold
    score in every fold.
  - The per-field model's top company-profile "fraud terms" are company names (`aptitude staffing`, `accion`).
    A separate company-profile channel makes it easier to memorise known operations, which does not carry over to
    new ones.
- **Logistic regression** shows the same picture: baseline 0.619 vs per-field 0.611 (5-fold mean).
- **Per-field + char** was not run, since neither part helped on its own.

**Which text field matters?** Each field was dropped from the per-field model in turn (linear SVM, 5 folds):

| Dropped field | 5-fold mean PR-AUC | Change vs all fields (0.611) |
|---|---|---|
| Description | 0.574 | −0.037 |
| Company profile | 0.578 | −0.033 |
| Title | 0.583 | −0.028 |
| Requirements | 0.601 | −0.010 |
| Benefits | 0.606 | −0.005 |

Top fraud terms by field (per-field logistic regression):

| Field | Top fraud terms |
|---|---|
| Title | administrative, writers, data entry, home, clerical |
| Description | apply using link, earn, post, projects |
| Requirements | computer, internet, motivated, home |
| Benefits | weekly pay, profit, salary, email |

## 2. Risk tiers on the group split

The tiers are the same as in the main notebook: Low below the 80th percentile, Medium 80th–95th, High above the 95th.
The cut-offs must be fixed before new postings arrive, so two ways of setting them from training data were compared:

- **A (original):** percentiles of the model's in-sample training scores.
- **B (recommended):** percentiles of cross-validated (out-of-fold) training scores, which behave like scores on
  unseen operations.

Model: tuned linear SVM, word TF-IDF + metadata (C = 1, balanced). Averages over the 5 outer folds:

| Tier (method B) | Share of postings | Fraud rate in tier | Share of all fraud |
|---|---|---|---|
| High (hold for review) | 5.2% (3.0–7.9%) | 59% (40–71%) | 60% (35–86%) |
| Medium (spot-check) | 15.3% (7.9–27.4%) | 7.0% (3.3–12.1%) | 19% (10–26%) |
| Low (publish) | 79.5% (64.7–88.1%) | 1.3% (0.3–2.5%) | 21% (5–45%) |

- **Method B hits the planned 5% / 15% / 80% workload on average.** Method A over-fills the review tiers (6.0% /
  22.9% / 71.1%), because in-sample scores are overconfident.
- **Fold 0 (the slide test fold):**
  - Method B: High 4.0% of postings, 71% fraud rate, 59% of fraud. Medium 7.9%, 12%, 20%. Low 88%, 1.2%, 21%.
  - Method A: High 4.9%, 65%, 66% of fraud. Medium 13.4%, 8.8%, 24%. Low 81.7%, 0.6%, 9.8%.
- **Compared with the old random-split tiers** (High tier held 96% of fraud and the Low tier only 0.6% of fraud): on unseen
  operations, roughly **1 in 5 fraudulent postings lands in the Low tier**. Ring matching and user reports are still
  needed for those.

High-tier cut-off options (method B, 5-fold mean). This is the trade-off a platform would choose from:

| High tier = above this percentile | Postings flagged | Precision | Fraud caught |
|---|---|---|---|
| 90th | 10.6% | 39% | 73% |
| 95th | 5.2% | 59% | 60% |
| 97.5th | 2.4% | 83% | 42% |
| 99th | 1.1% | 93% | 20% |

## Takeaways for the report

1. **Simple word TF-IDF + metadata stays the best feature set.** Character n-grams and per-field TF-IDF were tested
   with the same tuning and lost in all 5 folds. That justifies the simpler model.
2. **Description, company profile and title carry most of the text signal.** Requirements and benefits add little.
3. **The tuned SVM averages PR-AUC 0.63 across 5 unseen-operation folds** (0.68 on the test fold used on the slides).
4. **Tier cut-offs should be set from cross-validated scores,** so moderator workload matches plan. Even then,
   about 20% of fraud lands in the Low tier, which supports the two-layer recommendation.

Limitations:
- C = 1 (SVM) and C = 10 (logistic regression) sit at the top of their grids, the same grids as Experiment 2.
- Hyperparameters for the 5-fold check were tuned on fold 0's training data and then held fixed.
