# Project Status & Handoff

> **For teammates and their AI assistants:** read this file first. It records what exists, what the results are,
> what decisions were made, and what is left to do. Last updated: 2026-12-08 (feedback round).
>
> ⚠️ **Use the group-split numbers (section 3, "Group split" column) in the report and slides.** The random-split
> numbers overstate performance and appear only as a comparison (slide 6 and Limitations). Details:
> `docs/group_split_results.md`.

## 0. Where things stand (2026-12-08)

**Instructor feedback** asked for: SMOTE for class imbalance, precision and recall for the models, a context-aware
classifier (fine-tune a decoder-only LLM such as Qwen with LoRA to generate the label as text), and a Gradio GUI.

| Item | Status | Where |
|---|---|---|
| SMOTE + precision/recall | ✅ Done on real data. SMOTE does **not** improve ranking (SVM PR-AUC 0.682–0.686 for every strategy; 0.634 vs 0.634 over 5 folds); it only shifts the precision/recall trade-off | `notebooks/smote_precision_recall.ipynb`, `results/smote_*`, `figures/13_*`, `figures/14_*` |
| Qwen + LoRA classifier | ⚠️ Notebook ready and data prep tested; **needs one Colab GPU run (T4, about 30–45 min)** | `notebooks/qwen_lora_classifier.ipynb` + `data/group_split_assignments.csv` |
| Gradio app | ✅ Built and tested (ring check + risk score + explanations) | `app/` (run `python app/app.py --share`), screenshot `figures/15_gradio_app.png` |
| Report: 4. Key Results | ❌ **Missing from the Final Report**; full draft ready for review | `docs/report_draft_key_results.md` |
| Report: feedback additions | Draft ready (Methodology paragraphs, one-line edits, what to trim to stay ≤ 5 pages) | `docs/report_draft_key_results.md` |
| Slides | Deck had 12 slides and ~11 min of speech; must get to ≤ 10 slides, ≤ 10 min; add SMOTE line + app demo | `docs/presentation_guide_qa.md` |

**Docs index (read in this order):**
1. `docs/PROJECT_STATUS.md` (this file): status and to-dos
2. `docs/feedback_round.md`: everything added for the instructor feedback, with all numbers
3. `docs/report_draft_key_results.md`: text to paste into the report
4. `docs/presentation_guide_qa.md`: each slide's message, 25+ Q&A answers, who answers what
5. `docs/models_tuning_validation.md`: plain-language explanation of the models, tuning, cross-validation + appendix tables
6. `docs/group_split_results.md`, `docs/extra_experiments_results.md`: group split and Katerina's extra experiments

**Numbers convention:** headline results in the report and slides use **five-fold averages** (SVM PR-AUC 0.63; top 5%
catches 61%, top 20% catches 83%). Test-fold numbers (0.68, 66.5%, 91%) are also correct; say which one you mean.

**Open to-dos (Dec 8):**
1. Run `notebooks/qwen_lora_classifier.ipynb` in Colab and push `results/llm_lora_results.csv`; fill the two
   [PENDING] placeholders in the report draft.
2. Team review of `docs/report_draft_key_results.md` (Katerina: confirm before pasting Key Results), then paste into
   the Final Report and trim to 5 pages.
3. Slides: merge the two risk-score slides, add precision/recall + SMOTE line to slide 6, add an app demo slide; get
   to ≤ 10 slides and a timed run under 10 minutes.
4. Everyone: add your own AI prompts to `docs/prompt_log.md`.

## 1. The assignment (INSY 669/670 group project)
Course brief: "Social Media Management for Retail": apply text / image / network analytics to a real business problem.
Our topic (approved proposal): **Detecting Fraudulent Job Postings Using Text Analytics**.

**Five required deliverables**

1. Data file(s) + short data description (variables, source, sample size, cleaning)
2. Prompt log: every AI prompt, a summary of its output, and how it contributed
3. Code notebook (.ipynb/.py): sections for import, preprocessing, analysis, visualization, interpretation
4. Written report, **max 5 pages**: Executive Summary → Problem → Methodology → Key Results → Managerial Implications → Limitations & Future Directions
5. Presentation, **8–10 slides, 10 minutes max**, executive audience

**Grading:** novelty of questions 30% · appropriateness/reasoning of course techniques 30% ·
quality of tools + experimentation + **hyperparameter tuning** 30% · proposal 10% (done).

## 2. What has been done
* **Repo set up** (this repo, private for now; plan to make it public for portfolios after grading, with everyone's OK).
* **Full analysis notebook** `fraud_job_postings_analysis.ipynb` (same code in `fraud_job_postings_analysis.py`), run on the real data:
  1. Data import + description table (`results/data_description.csv`)
  2. Text cleaning: EMSCAD's hashed `#URL_…#`, `#EMAIL_…#`, `#PHONE_…#` placeholders → tokens; glued words split
  3. Feature groups: **TEXT** (TF-IDF over title/company profile/description/requirements/benefits + text stats) and
     **META** (logo, questions, telecommuting, salary given, missing-field flags, employment type, experience, education, industry, function, country)
  4. EDA charts (class balance, fraud rate by metadata and industry, profile length)
  5. **Experiment 1:** text vs metadata vs combined (same logistic regression)
  6. **Experiment 2:** 4 models tuned with GridSearchCV (5-fold, PR-AUC): logistic regression, linear SVM, Complement NB, random forest.
     Grids cover n-grams, regularisation C, class weighting, NB alpha, RF leaf size
  7. Interpretation: top logistic regression coefficients
  8. Unsupervised: NMF topic modeling (k chosen by elbow): fraud rate per topic and "fraud archetypes"
  9. **Fraud-risk score (0–100)**, capture curve (fraud caught vs % reviewed), review tiers
  10. Error analysis (missed fraud, false alarms)
* Outputs: 10 charts in `figures/`, result tables in `results/`, headline numbers in `results/summary.json`.
* Evaluation protocol: stratified 80/20 split, test set used once; all tuning by 5-fold CV on train.
  **Primary metric PR-AUC** (accuracy is useless: 95.2% of postings are legitimate). Also ROC-AUC, Recall@5% and Precision@5%.
* **Group-aware split + scam-ring network** in `notebooks/alex_group_split.ipynb` (same code in `.py`; needs `networkx`):
  1. Network: postings linked when they share a company profile, a (near-)identical description, an email or a phone
     number; each connected component = one **operation**, all-fraud operations with 2+ postings = **scam rings**
  2. Experiments 1 and 2 rerun with `StratifiedGroupKFold` (no operation on both sides of the test split or any CV fold),
     next to the original random split. Same preprocessing, features, models and grids
  3. 5-fold stability check, memorisation check on the top fraud words, Experiment 3 (vocabulary used by ≥3 operations)
  4. Outputs: `figures/11_network_scam_rings.png`, `figures/12_random_vs_group_split.png`, `results/group_split_*`,
     `results/network_scam_rings.csv`, `results/random_vs_group_split.csv`, summary in `docs/group_split_results.md`

## 3. Results (test set: 3,576 postings, 4.8% fraud)
**Use the "Group split" column.** It tests on scam operations the model has never seen, which is what a platform needs.

| Finding | Random split (old) | **Group split (use this)** |
|---|---|---|
| Metadata only (LR), PR-AUC | 0.44 | **0.43** |
| Text only (LR), PR-AUC | 0.93 | **0.45** |
| Text + metadata (LR), PR-AUC | 0.92 | **0.60** |
| Best tuned model: **Linear SVM** | 0.97 (C=1, no class weight) | **0.68** (C=1, balanced) |
| Tuned logistic regression | 0.96 | **0.66** (C=10, balanced, 1–2-grams) |
| Random forest / Complement NB | 0.95 / 0.92 | **0.52 / 0.52** |
| Review top 5%: share of fraud caught | 93% | **66.5%** (64% of reviewed are fraud) |
| Review top 20%: share of fraud caught | 99% | **91%** |

* Dataset: 17,880 postings, 866 fraudulent (4.8%).
* **Text vs metadata:** under the group split, combining text and metadata helps (0.60 vs 0.45 on the test fold;
  0.58 vs 0.54 averaged over 5 folds). Group-split scores vary a lot by fold (0.36–0.79), so word this carefully.
* **Risk tiers:** `results/risk_tiers.csv` (high-risk tier of 225 postings holding 96% of fraud) uses the **old random
  split**. For slide 9 use `results/group_split_review_budget.csv` (fraud caught when reviewing the top 1–20%).
* **Scam rings:** 4,261 operations, 73 scam rings (largest 101 postings). 67% of fraudulent postings belong to a repeat
  operation. Under the random split, 70% of test-set fraud had a ring sibling in training.
* **Fraud language:** 6 of the top 20 LR fraud features are used by only 1–2 operations (company names such as
  `accion`, `aptitude staffing`). General signals used by many operations: `data entry`, `administrative`, `earn`,
  `money`, "apply using link". See `results/group_split_top_fraud_features.csv`.

**Fraud archetypes found by NMF (no labels used):** home-based data entry / payroll typist ("earn $100–200 daily"),
urgent part-time cash jobs, cruise-staff / visa / "free accommodation" offers, generic admin/customer-service postings.
Themes with the most fraud: home/sales-rep and oil & energy (Tidewater-style) postings; teaching abroad (TEFL) has almost none.

## 4. Known issue (resolved): company memorisation
Some top fraud features were **company names**, because the same scam operations post many times and a random split put
copies of one operation in both train and test. **Fixed** in `notebooks/alex_group_split.ipynb` with a group-aware split
on network-based operations (section 2). The random vs group comparison is itself a finding for Key Results and
Limitations. Remaining limitation: operations are linked only by exact contact hashes and near-identical text, so scammers
who change emails and rewrite ads would not be linked and some leakage may remain.

## 5. To do
| # | Task | Notes |
|---|---|---|
| 1 | ~~Group-aware split fix~~ ✅ done | `notebooks/alex_group_split.ipynb`; results in section 3 |
| 2 | Review the notebook as a team | Everyone must be able to explain every section in Q&A |
| 3 | Name the NMF topics/archetypes in plain business language | `results/nmf_fraud_archetypes.csv`; consider k values other than 10/5 |
| 4 | ~~Optional extra experiments~~ ✅ done (Katerina) | char n-grams, field-level TF-IDF, tiers: `docs/extra_experiments_results.md` |
| 4b | ~~Instructor feedback: SMOTE, precision/recall, Gradio~~ ✅ done · Qwen + LoRA needs a Colab run | See section 0 |
| 5 | Data description write-up (deliverable 1) | Start from `results/data_description.csv`; dataset itself stays out of git (Kaggle link in README) |
| 6 | Keep the prompt log updated (deliverable 2) | `docs/prompt_log.md`: **every teammate adds their own prompts** |
| 7 | Write the 5-page report (deliverable 4) | Google Drive; structure in section 1 |
| 8 | Build the 8–10 slides (deliverable 5) | Outline in section 6 |
| 9 | Frame the topic for the course | The brief is social media and retail; frame it as platform trust & safety / brand impersonation on job platforms (LinkedIn, Indeed) |
| 10 | Before going public | Team consent, recruiter-friendly README with the capture-curve chart on top |

Owners: agreed in the group chat (see the task table there).

## 6. Slide outline (10 slides, ~1 min each)
1. Title + hook (harm of job scams to students and newcomers)
2. Problem: moderators can't check every posting, so this is a triage problem
3. Data: EMSCAD, 17,880 postings, 4.8% fraud (imbalance)
4. Approach: pipeline diagram (text / meta / combined → models → risk score; NMF side branch)
5. Where the signal is (group split): text 0.45, metadata 0.43, combined 0.60 (`figures/12_…`, left panel)
6. Experimentation & tuning: random vs group split, best model 0.97 → 0.68 (`figures/12_…`), the 30% tuning criterion
7. What fraud language looks like: general words used by many operations, not company names (`results/group_split_top_fraud_features.csv`)
8. Fraud archetypes from NMF (`figures/08_…` + archetype table); optional scam-ring network (`figures/11_…`)
9. **Risk score in practice: top 5% → 66.5% of fraud from unseen operations** (`figures/12_…`, right panel)
10. Recommendations (score routes postings to human review, not auto-removal; flag postings that match known scam rings) + limitations (random split overstates scores, 2012–2014 data, scammer drift)

## 7. Working conventions
* Dataset: download `fake_job_postings.csv` from Kaggle ("Real or Fake Job Posting Prediction") into `data/` (gitignored).
* `pip install -r requirements.txt`; a full run takes about 15–25 min (the random forest grid is the slowest part).
  The group-split notebook takes about 25–40 min because both splits run the full grid search.
* One person owns the main notebook; others experiment in `notebooks/<name>_*.ipynb` and merge what works.
* Clear notebook outputs before committing, or edit the `.py` version.
* Report, slides and prompt log drafts: shared Google Drive. Code, figures, results: this repo.
