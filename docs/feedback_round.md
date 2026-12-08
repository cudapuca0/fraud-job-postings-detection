# Feedback round: what was added and what it found

Instructor feedback: *"Try SMOTE for class imbalance. Report precision and recall for models. Try a context aware
classifier. You can fine-tune a decoder-only language model (like QWEN that we used in class) with LoRA on labeled
classification data and train it to generate the class label as text. Finally try and see if you can create a GUI for
your classifier (you can use Gradio like seen in class examples)."*

All new work uses the same data, preprocessing, scam-operation groups and group-aware split as
`notebooks/alex_group_split.py`. Test fold: 3,576 postings, 4.8% fraud, **only scam operations never seen in
training**.

| Feedback item | Status | Where |
|---|---|---|
| SMOTE for class imbalance | ✅ Done, run on the real data | `notebooks/smote_precision_recall.ipynb` (.py) · `results/smote_*` · `figures/13_*` |
| Precision and recall for models | ✅ Done, all 4 models × 3 operating points | `results/smote_test_precision_recall.csv` · `figures/14_*` |
| Context-aware classifier: Qwen + LoRA, label generated as text | ⚠️ Notebook ready, **needs one Colab GPU run** | `notebooks/qwen_lora_classifier.ipynb` |
| Gradio GUI | ✅ Built and tested | `app/` (see `app/README.md`) |

## 1. SMOTE: it does not improve ranking, it moves the precision/recall trade-off

**Setup.** Five imbalance strategies for the two best models: none, class weights (what we used), random
oversampling, SMOTE, SMOTE + class weights. Resampling happens inside each training fold only, after TF-IDF, never on
validation or test data. Tuned with 5-fold `StratifiedGroupKFold` on PR-AUC: `C`, the target fraud:legit ratio
(0.1, 0.25, 0.5, 1.0) and SMOTE's `k_neighbors` (3, 5, 10). **180 settings × 5 folds.**

**Test fold (linear SVM):**

| Strategy | Best settings | PR-AUC | Precision* | Recall* | F1* | Fraud caught, top 5% |
|---|---|---|---|---|---|---|
| None | C = 1 | 0.686 | 0.85 | 0.42 | 0.56 | 68.2% |
| Class weights | C = 1 | 0.682 | 0.77 | 0.51 | 0.62 | 66.5% |
| Random oversampling | C = 1, ratio 0.25 | 0.686 | 0.82 | 0.47 | 0.60 | 67.6% |
| SMOTE | C = 1, ratio 0.5, k = 5 | 0.684 | 0.80 | 0.49 | 0.60 | 67.1% |
| SMOTE + class weights | C = 1, ratio 0.5, k = 5 | 0.684 | 0.79 | 0.50 | 0.62 | 67.1% |

\* at the model's default decision threshold.

**All 5 outer folds (linear SVM, mean PR-AUC):** SMOTE 0.634 · class weights 0.634 · none 0.633. SMOTE beat class
weights in 2 of 5 folds. Logistic regression shows the same pattern (0.655–0.665 across strategies).

**Interpretation (for the report).**
* Every strategy ranks postings almost identically (PR-AUC within 0.004; fold-to-fold spread is ±0.15). Imbalance
  handling does not help the model *find* fraud.
* What it changes is **where the default cut-off falls**: with no correction the model flags fewer postings
  (precision 0.85, recall 0.42); class weights and SMOTE flag more (precision ≈ 0.78, recall ≈ 0.50).
* So for a moderation tool, **choosing the review budget or threshold is the real lever**, not resampling. That is
  what the risk tiers already do.
* SMOTE on TF-IDF creates synthetic postings by averaging word vectors of two scams; for text this produces
  "documents" no scammer wrote, which may explain why it adds nothing over simple oversampling.

## 2. Precision and recall for all models (test fold)

| Model (tuned) | PR-AUC | Default threshold: precision / recall | F1-optimal threshold†: precision / recall / F1 | Top 5%: precision / recall |
|---|---|---|---|---|
| Linear SVM (class weights) | 0.682 | 0.77 / 0.51 | 0.79 / 0.47 / 0.59 | 0.64 / 0.67 |
| Logistic regression (class weights) | 0.660 | 0.69 / 0.56 | 0.74 / 0.45 / 0.56 | 0.62 / 0.64 |
| Random forest | 0.523 | 1.00 / 0.05 | 0.74 / 0.39 / 0.51 | 0.51 / 0.53 |
| Complement Naive Bayes | 0.515 | 0.56 / 0.54 | 0.66 / 0.28 / 0.40 | 0.54 / 0.56 |

† threshold chosen on out-of-fold training scores, then applied unchanged to the test fold.

The random forest's default threshold flags almost nothing (recall 0.05): its probabilities for unseen scams rarely
pass 0.5, another sign that it learned specific rings. `figures/14_precision_recall_curves.png` shows the full curves.

## 3. Context-aware classifier: Qwen2.5-0.5B-Instruct + LoRA (to run in Colab)

`notebooks/qwen_lora_classifier.ipynb` fine-tunes a decoder-only language model to **write the answer**
("fraudulent" / "legitimate") after reading the posting plus its metadata as a chat prompt. Loss is computed only on
the answer tokens; LoRA (rank 16, all attention and MLP projections) trains about 1% of the weights.

* Same split: it reads `data/group_split_assignments.csv` (written by the SMOTE notebook), so the test fold is
  identical. Validation = 10% of training *operations*, held out the same way.
* Imbalance: all fraud training postings + 3 legitimate per fraud (undersampling). The search over LoRA rank, learning
  rate and this ratio is in the notebook (`TUNE = True`).
* Compared against the **zero-shot** model (same prompt, no training) to show what fine-tuning adds.
* Ranking score = probability of writing "fraudulent" vs "legitimate", so PR-AUC and the top-5% numbers are directly
  comparable with the table above.

**To run:** Colab → Runtime → T4 GPU → upload the notebook, `data/fake_job_postings.csv` and
`data/group_split_assignments.csv` → Run all (about 30–45 min). It writes `results/llm_lora_results.csv`; send that
file back and the results table can be filled in. Not run yet: this workspace has no GPU and cannot download models.

## 4. Gradio GUI

`app/app.py`: paste a posting → **Layer 1** known-ring check (same company profile, email/phone, or ≥ 90% similar
description as one of the 73 rings) → **Layer 2** risk score 0–100, tier, and the words/fields that pushed it up or
down. Tested: both fraud examples score High (one matches a 52-posting ring), both real examples score Low, and a
hand-written scam posting scores 100 with "apply using link" and "earn" among the reasons.

Screenshot for slides: `figures/15_gradio_app.png`. Live demo: `python app/app.py --share` gives a public link.

## 5. What to add to the report and slides

**Report** (keep within 5 pages):
* Methodology: one paragraph on imbalance handling (SMOTE vs class weights vs oversampling, resampling inside training
  folds only) and one on the Qwen + LoRA classifier.
* Key results: the SMOTE finding (section 1 interpretation, 2–3 sentences), the precision/recall table (section 2),
  and the Qwen result once it has run.
* Managerial implications: the Gradio tool shows how moderators would use the two layers; the review budget or
  threshold, not resampling, sets the precision/recall trade-off.

**Slides:** add precision/recall columns to slide 6; one line on SMOTE (e.g. "SMOTE, oversampling and class weights
rank postings the same (PR-AUC 0.68 ± 0.004); they only move the precision/recall trade-off"); a demo slide with the
app screenshot (replacing the duplicate risk-score slide keeps the deck at 11).
