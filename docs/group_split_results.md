# Group-aware split & scam-ring network: results

> For teammates and their AI assistants. Notebook: `notebooks/alex_group_split.ipynb` (same code in `.py`).
> Fixes the known issue in `PROJECT_STATUS.md` section 4. Last updated: 2026-11-27.

## What was done
1. **Posting network.** Postings are linked when they share a company profile, an identical or near-identical
   description (TF-IDF cosine ≥ 0.9), an email or a phone number (EMSCAD hashes, so the same hash = the same contact).
   Each connected component is one **operation**; all-fraud operations with 2+ postings are **scam rings**.
   URLs are not used as links: a few generic URL hashes would merge a third of the data into one component.
2. **Group-aware evaluation.** Experiments 1 and 2 rerun with `StratifiedGroupKFold` (operations never appear on both
   sides of the test split or of any CV fold), next to the original random split. Preprocessing, features, models and
   grids are unchanged. The random-split rerun reproduces the main notebook's numbers exactly.
3. **Memorisation check + Experiment 3.** Counted how many scam operations use each top "fraud word", and refit the
   tuned models keeping only n-grams used by at least 3 operations.

## Network findings
| Finding | Number |
|---|---|
| Operations (connected components) | 4,261, of which 1,385 have 2+ postings; largest 726 |
| Scam rings (all-fraud, 2+ postings) | 73; the largest has 101 postings |
| Fraudulent postings that belong to a repeat operation | 578 of 866 (**67%**) |
| Multi-posting operations that are all-fraud or all-legit | 1,379 of 1,385: knowing the operation ≈ knowing the label |
| Random split: test fraud whose ring also appears in training | **70%** (group split: 0%) |

Example rings (`results/network_scam_rings.csv`): "Home Based Payroll Typist… Earn $100–$200 Daily" (50 postings,
linked by shared email), "Cruise Staff Wanted *URGENT*" (21 near-identical postings), "Data Entry Admin/Clerical –
Work From Home" (21), remote admin/data-entry clerks (20, all telecommuting).

## Random vs group split (test set, 3,576 postings, 4.8% fraud)
| Setup | Random split | Group split |
|---|---|---|
| Exp 1 LR: metadata only | 0.44 | 0.43 |
| Exp 1 LR: text only | 0.93 | 0.45 |
| Exp 1 LR: text + metadata | 0.92 | 0.60 |
| Exp 2 tuned **Linear SVM** (best by CV in both) | **0.97** | **0.68** |
| Exp 2 tuned logistic regression | 0.96 | 0.66 |
| Exp 2 tuned random forest | 0.95 | 0.52 |
| Exp 2 tuned Complement NB | 0.92 | 0.52 |
| Review top 5% → share of fraud caught (best model) | 93% | **66.5%** (64% of reviewed are fraud) |
| Review top 20% → share of fraud caught | 99% | 91% |

PR-AUC unless stated. Best params under the group split: SVM C=1, `class_weight="balanced"`; LR C=10, balanced,
1–2-grams; RF min_samples_leaf=3. Full tables: `results/random_vs_group_split.csv`, `results/group_split_exp2.csv`,
`results/group_split_review_budget.csv`.

**Stability (5 outer folds, Exp 1 LR, PR-AUC mean ± sd):** group split: text + metadata 0.58 ± 0.16 (range 0.36–0.79),
text 0.54 ± 0.15, metadata 0.34 ± 0.12. Random split: text 0.90 ± 0.03, text + metadata 0.89 ± 0.03,
metadata 0.44 ± 0.03. Group-split scores vary a lot by fold because a few large rings decide much of each test set.

## What this changes in the story
1. **Headline numbers.** The honest estimate for a *new* scam operation is the group split: PR-AUC ≈ 0.68, and
   reviewing the top 5% catches about two-thirds of fraud (not 93%). The random split mainly measures recognition
   of operations already seen.
2. **Text vs metadata.** Text is still the stronger single source, but most of its random-split advantage came from
   memorising operations. Metadata barely changes (it cannot memorise a company). Under the group split, combining
   text and metadata helps (0.60 vs 0.45 on the test fold; 0.58 vs 0.54 on average), which reverses the earlier
   "combining adds nothing".
3. **Model complexity.** Linear models hold up best; random forest and Naive Bayes lose the most, i.e. they memorise
   more. The interpretable logistic regression stays about 0.02 behind the best model.
4. **Fraud language.** 6 of the top 20 LR fraud features are used by only 1–2 operations (`accion`,
   `aptitude staffing`, `bright edge`, `novation`, `kuala lumpur`): company names, not fraud language. General
   signals used by many operations: `apply using link` / `link urltoken`, `data entry` (48 operations),
   `administrative`, `earn`, `money`. See `results/group_split_top_fraud_features.csv`.
5. **Experiment 3.** Dropping n-grams used by fewer than 3 operations removes 34% of the vocabulary with no loss
   (LR 0.660 → 0.657, SVM 0.682 → 0.679), so company-specific words were not helping on new operations.
   The filter counts all postings, legitimate ones too, so a few ring-specific words (aptitude, staffing solutions,
   kuala lumpur) still rank high in that model. For the "what fraud language looks like" slide, show only features
   used by many *fraud* operations (the count column in `results/group_split_top_fraud_features.csv`).
6. **Business recommendation.** 67% of fraud comes from repeat operations, so a platform should also link each new
   posting to known scam rings (shared contact details or near-identical text). That catches repeats cheaply and
   leaves the model for new operations.

## Slides affected
| Slide | Owner | Update |
|---|---|---|
| 5 Where the signal is | Katerina | add group-split bars (`figures/12_…` left panel) |
| 6 Experimentation & tuning | Katerina | random vs group split comparison (`figures/12_…`) |
| 7 Fraud language + memorisation fix | Julia | top features table with "operations using it"; Exp 3 |
| 8 Archetypes (optional add) | Mia | scam-ring network (`figures/11_…`) |
| 9 Risk score | Mia | top 5% → 66.5% under group split (`figures/12_…` right panel) |
| 10 Recommendations + limitations | Alex | ring matching recommendation; random split overstates |

## Merging into the main notebook
Sections 3–8 of the experiment notebook can be added after the main notebook's section 7 (Experiment 2). The only new
dependency is `networkx` (added to `requirements.txt`). Full run ≈ 25–40 min because both splits run the full grid.
