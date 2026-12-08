# Models, tuning and validation: technical explainer and appendix

Daniel (with Claude), 2026-12-01. Live version with the cross-validation diagram:
https://claude.ai/artifact/81gSW89zAF57F9qwPVhQAT · Feedback-round additions (SMOTE, precision/recall, Qwen + LoRA,
Gradio) are in `docs/feedback_round.md`.

## At a glance

We compared four classifiers, tuned each one with a grid search, and graded them only on scam operations they had
never seen. **The tuned linear SVM won (test PR-AUC 0.68)**, with the more interpretable logistic regression close
behind (0.66).

- **Models:** logistic regression, linear SVM, Complement Naive Bayes, random forest.
- **Tuning:** `GridSearchCV`, 5-fold cross-validation, optimising PR-AUC. 26 settings across the four models.
- **Validation:** `StratifiedGroupKFold`. Every scam operation sits entirely in training or entirely in testing, in the
  final test split and in every tuning fold.
- **Why it matters:** with a normal random split the same models scored 0.92–0.97, because they recognised scam rings
  they had already seen. The group split gives the honest number for a platform facing a new scammer.

Test set: 3,576 postings, 4.8% fraudulent.

## 1. The models used

All four models receive the same input: TF-IDF features (one column per word or two-word phrase, up to 50,000), a few
text statistics, and the metadata (logo, salary, remote work, missing fields, industry and so on).

| Model | How it decides, in plain terms | Strength for us | Weakness for us | Test PR-AUC (group split) |
| --- | --- | --- | --- | --- |
| **Linear SVM** | Draws the boundary between fake and real postings that leaves the widest possible gap to the nearest examples | Very strong on many sparse text columns; ignores noise | Gives a score, not a probability; harder to explain than LR | **0.682** |
| **Logistic regression** | Gives every word and metadata field a weight; adds them up into a fraud probability | Weights can be read directly ("earn" pushes towards fraud) | Assumes each signal adds up independently | 0.660 |
| **Random forest** | 300 decision trees each vote; each tree asks a series of yes/no questions | Can capture combinations (no logo *and* remote) | Memorises specific postings; slow on 10,000+ word columns | 0.523 |
| **Complement Naive Bayes** | Counts how often each word appears in fake vs real postings and multiplies the odds | Fast; designed for imbalanced text classes | Assumes words are independent; weakest here | 0.515 |

**The SVM, explained.** Picture every posting as a point in a huge space, one direction per word or phrase. A support
vector machine looks for the flat boundary that separates fake from real postings with the **widest margin**. Only the
closest postings (the "support vectors") decide where the boundary goes. We used a linear SVM (`LinearSVC`): the
boundary is a weighted sum of the features, fitted to maximise the margin. A posting's distance from the boundary is its
raw score, turned into the 0–100 risk score by ranking. Two settings control it: **C** (how much it may bend to fit
every training posting; high C can overfit) and **class weight** (whether a mistake on a rare fraud posting counts
more).

## 2. Model fine-tuning

Exhaustive grid search (`GridSearchCV`): every combination of candidate settings was trained and scored; the best mean
cross-validated PR-AUC was refitted on the full training set.

1. Each model sits in a `Pipeline` with its feature builder, so TF-IDF vocabulary and scalers are re-learned inside
   every fold (no leakage from validation folds).
2. Each combination is trained on 4 folds of the training set and scored on the 5th, five times.
3. Scoring = PR-AUC (`average_precision`); accuracy would be useless with 95.2% real postings.
4. The best combination is refitted on all training data (`refit=True`).
5. The final model is chosen by CV score, never by the test score; the test set is used once.

| Model | Hyperparameter | What it controls | Values tried |
| --- | --- | --- | --- |
| Logistic regression | `C` | Regularisation: lower = simpler model | 0.1, 1, 10 |
| Logistic regression | `class_weight` | Whether rare fraud cases count more | None, balanced |
| Logistic regression | `ngram_range` | Single words, or words + two-word phrases | (1,1), (1,2) |
| Linear SVM | `C` | Margin width vs fitting every posting | 0.01, 0.1, 1 |
| Linear SVM | `class_weight` | Whether rare fraud cases count more | None, balanced |
| Complement NB | `alpha` | Smoothing for rarely seen words | 0.01, 0.1, 0.5, 1.0 |
| Random forest | `min_samples_leaf` | Smallest group a tree may split down to | 1, 3 |
| Random forest | `class_weight` | Whether rare fraud cases count more | None, balanced_subsample |

12 + 6 + 4 + 4 = **26 combinations**, each fitted 5 times. Grid search rather than random/Bayesian search because the
grids are small, so trying every combination is affordable, reproducible and shown as a complete table.

## 3. Model selection

The four models span the main text-classification families, from most interpretable to most flexible, answering the
proposal's question: **does a more complex model beat an interpretable baseline?** It did not.

- **Logistic regression:** the proposal's baseline; its weights show which words drive a score.
- **Linear SVM:** the standard strong performer on sparse, high-dimensional text (50,000 columns, about 14,000
  training postings).
- **Complement Naive Bayes:** built for imbalanced text classes (4.8% fraud).
- **Random forest:** the non-linear check, able to learn combinations of signals.

Suitability: all handle tens of thousands of sparse columns; each can weight the rare class; each produces a
continuous score for a review queue; the linear models are fast and explainable.

Under the group split the linear models came out on top (SVM 0.68, LR 0.66). Random forest and Naive Bayes lost about
0.41–0.42 PR-AUC from their random-split scores, against 0.29–0.30 for the linear models, so they relied more on
memorising rings.

| Alternative | Why not used (in the main comparison) |
| --- | --- |
| Gradient boosting (XGBoost, LightGBM) | Same non-linear family as random forest, which memorised the most |
| Fine-tuned language models | Need GPUs; added in the feedback round as Qwen + LoRA (`notebooks/qwen_lora_classifier.ipynb`) |
| Sentence embeddings + linear model | Future work |
| Accuracy-optimised models | Rejected: with 95% real postings, accuracy rewards flagging nothing |

## 4. Cross-validation

**5-fold `StratifiedGroupKFold`** at two levels: once to set aside the test set, and again inside the training set for
every grid search. "Group" keeps each scam operation whole; "stratified" keeps the 4.8% fraud rate in every fold.

Why: 67% of fraudulent postings belong to repeat operations, and operations are almost perfectly pure (1,379 of 1,385
multi-posting operations are all-fraud or all-real). With ordinary `StratifiedKFold`, 70% of fraudulent test postings
had a sibling from the same ring in training, inflating PR-AUC from 0.68 to 0.97. Grouping simulates the real use case:
catching the next, unseen scam operation.

Leakage prevention: grouped outer split (0% of test fraud with a ring sibling in training); grouped inner tuning folds;
features fitted inside each fold; test set used once; Experiment 3 vocabulary check (PR-AUC changed by only 0.003 when
ring-specific words were removed); fold variance reported (0.36–0.79 for Experiment 1). Remaining risk: scammers who
change contact details and rewrite their ads are not linked.

## Appendix

### A. Feature and pipeline configuration

| Component | Setting |
| --- | --- |
| Text input | Title, company profile, description, requirements, benefits; URL/email/phone placeholders turned into tokens |
| TF-IDF | English stop words removed, min_df = 3, max_df = 0.9, sublinear tf, up to 50,000 terms (random forest: 10,000 single words) |
| Text statistics | Log word counts per field, counts of URL, email, phone, all-caps words and money symbols; standardised (Naive Bayes: min-max) |
| Metadata | Logo, screening questions, remote, salary given, 10 missing-field flags; one-hot employment type, experience, education, industry, function, country (categories under 20 postings grouped) |
| Fixed settings | LR: liblinear, 3,000 iterations · SVM: 5,000 iterations · RF: 300 trees · seed 42 |

### B. Best hyperparameters and tuning results (group split, test fold)

| Model | Best settings | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Fraud caught, top 5% | Precision, top 5% |
| --- | --- | --- | --- | --- | --- | --- |
| **Linear SVM** | C = 1, balanced | 0.576 | **0.682** | 0.949 | 66.5% | 64.2% |
| Logistic regression | C = 10, balanced, 1–2-word phrases | 0.560 | 0.660 | 0.954 | 63.6% | 61.5% |
| Random forest | min_samples_leaf = 3, class_weight = None | 0.560 | 0.523 | 0.908 | 52.6% | 50.8% |
| Complement NB | alpha = 0.01 | 0.516 | 0.515 | 0.938 | 55.5% | 53.6% |

Per-setting CV scores: random split in `results/exp2_all_grid_results.csv`; for the imbalance grid (180 settings) in
`results/smote_grid_all_settings.csv`.

### C. Random split vs group split (test PR-AUC)

| Experiment | Setup | Random split | Group split | Drop |
| --- | --- | --- | --- | --- |
| Exp 1 (LR) | Metadata only | 0.435 | 0.426 | 0.009 |
| Exp 1 (LR) | Text only | 0.926 | 0.451 | 0.475 |
| Exp 1 (LR) | Text + metadata | 0.922 | 0.601 | 0.321 |
| Exp 2 (tuned) | Linear SVM | 0.972 | 0.682 | 0.289 |
| Exp 2 (tuned) | Logistic regression | 0.964 | 0.660 | 0.304 |
| Exp 2 (tuned) | Random forest | 0.948 | 0.523 | 0.424 |
| Exp 2 (tuned) | Complement NB | 0.923 | 0.515 | 0.408 |

### D. Stability across the 5 outer group folds (Experiment 1, PR-AUC)

| Features | Mean | Std. dev. | Min | Max | Random split mean |
| --- | --- | --- | --- | --- | --- |
| Text + metadata | 0.575 | 0.160 | 0.363 | 0.790 | 0.892 |
| Text only | 0.537 | 0.149 | 0.337 | 0.725 | 0.903 |
| Metadata only | 0.342 | 0.121 | 0.212 | 0.488 | 0.443 |

### E. Review budget: share of fraud caught (best model, test fold)

| Postings reviewed | Fraud caught, group split | Reviewed postings that are fraud | Fraud caught, random split | Random spot-checks |
| --- | --- | --- | --- | --- |
| 1% | 19.1% | 91.7% | 20.8% | 1% |
| 2% | 35.8% | 86.1% | 41.6% | 2% |
| 5% | 66.5% | 64.2% | 93.1% | 5% |
| 10% | 75.7% | 36.6% | 98.8% | 10% |
| 20% | 90.8% | 22.0% | 99.4% | 20% |

### F. Experiment 3: removing ring-specific words

| Model | Vocabulary | Terms | Test PR-AUC | Fraud caught, top 5% |
| --- | --- | --- | --- | --- |
| Linear SVM | All terms | 50,000 | 0.682 | 66.5% |
| Linear SVM | Terms used by ≥ 3 operations | 32,796 | 0.679 | 65.3% |
| Logistic regression | All terms | 50,000 | 0.660 | 63.6% |
| Logistic regression | Terms used by ≥ 3 operations | 32,796 | 0.657 | 63.6% |

### G. Network used for grouping

| Measure | Value |
| --- | --- |
| Links between postings | 139,723 (126,332 near-identical description, 12,865 shared company profile, 462 shared email, 64 shared phone) |
| Operations | 4,261, of which 1,385 have 2+ postings; largest 726 |
| Scam rings (all-fraud, 2+ postings) | 73 |
| Fraudulent postings in repeat operations | 578 of 866 (66.7%) |
| Mixed operations | 6, covering 106 postings |
| Test fraud with a ring sibling in training | 69.9% random split · 0% group split |
