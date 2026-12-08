# Report draft: Key Results and feedback-round additions

Draft by Daniel (with Claude), 2026-12-08. **Status: for team review before it goes into the Final Report (Google Doc).**
Live, commentable version: https://claude.ai/artifact/YEDE5TyBA3e1EgBR1dcpbP

## How to use this draft

The Final Report currently jumps from 3. Methodology to 5. Managerial Implications, so **4. Key Results is missing**,
and none of the instructor-feedback work is in it yet. Everything below is written to paste into the report once the
team agrees.

| Piece | Goes into the report | Length |
| --- | --- | --- |
| New section 4. Key Results | Between Methodology and Managerial Implications | about 0.7 page |
| Three Methodology paragraphs | End of section 3 | about 0.3 page |
| Executive Summary, Implications and Future Directions edits | Replace or add one sentence each | net about 0 |

The report is about 4 pages now, so this brings it to roughly 5. The "Fitting into 5 pages" section lists what to trim
if it runs over.

**Numbers convention.** The report already uses five-fold averages for the headline results (PR-AUC 0.63, 61% of fraud
in the top 5%). The draft keeps that and adds test-fold numbers only where only those exist (precision and recall,
SMOTE).

**Pending:** the Qwen + LoRA results. The text has a marked placeholder that takes one sentence once the Colab run is
done.

## Draft: 4. Key Results

**Repeat scam operations dominate, and they inflate standard evaluations.** The posting network contains 4,261
operations; 73 are scam rings (all-fraud, two or more postings), and they account for 67% of fraudulent postings, with
the largest posting 101 times. Under a conventional random split, 70% of fraudulent test postings had a posting from the
same operation in training, and every text model scored 0.92–0.97 PR-AUC. Testing only on unseen operations lowered
scores by about 0.3, which shows the random split rewards recognising rings rather than detecting fraud.

**Text carries most of the signal, and metadata adds to it.** Averaged over five group folds, logistic regression
scored 0.34 PR-AUC on metadata alone, 0.54 on text alone and 0.58 on both, and the combination won in four of five
folds. Character n-grams and separate TF-IDF per field did not beat plain word TF-IDF in any fold; removing one field
at a time showed the description, company profile and title carry the most signal.

**The simple linear models generalise best.**

| Model (tuned) | PR-AUC, random split | PR-AUC, unseen operations | Precision / recall at default threshold | Precision / recall, riskiest 5% |
| --- | --- | --- | --- | --- |
| Linear SVM (C = 1, balanced) | 0.97 | **0.68** (5-fold mean 0.63) | 0.77 / 0.51 | 0.64 / 0.67 |
| Logistic regression (C = 10, balanced, bigrams) | 0.96 | 0.66 (5-fold mean 0.62) | 0.69 / 0.56 | 0.62 / 0.64 |
| Random forest (leaf ≥ 3) | 0.95 | 0.52 | 1.00 / 0.05 | 0.51 / 0.53 |
| Complement Naive Bayes (α = 0.01) | 0.92 | 0.52 | 0.56 / 0.54 | 0.54 / 0.56 |

*Unseen-operation scores are on the held-out test fold (3,576 postings, 4.8% fraud) unless marked as 5-fold means.*

The random forest and Naive Bayes lost the most when rings were held out; the forest's default threshold flags almost
nothing (recall 0.05), consistent with having learned specific operations. Logistic regression trails the SVM by only
0.01–0.02 while remaining fully interpretable.

**Resampling does not improve detection; it moves the precision–recall trade-off.** Across 180 tuned settings, SMOTE,
random oversampling, class weights and no correction ranked postings almost identically (linear SVM test PR-AUC
0.682–0.686; five-fold means 0.633–0.634; SMOTE beat class weights in two of five folds). What changed was the default
cut-off: without correction the SVM flagged fewer postings (precision 0.85, recall 0.42), while class weights or SMOTE
flagged more (about 0.78 and 0.50). For a moderation team, the review budget is therefore the lever that matters.

**The model learns shared scam language, not company names.** The strongest fraud signals, "administrative", "data
entry", "earn", "money" and "apply using link", are each used by 17 to 67 separate scam operations. Dropping every term
used by fewer than three operations removed 34% of the vocabulary and changed PR-AUC only from 0.682 to 0.679.

**Fraud comes in recognisable types.** NMF on fraudulent postings, without labels, found home-based payroll and
data-entry jobs (15% of fraud), urgent cash jobs (6%), work-from-home administration (4%) and cruise-staff offers with
visa perks (3%); the remaining 72% resemble ordinary corporate postings. The largest scam rings match these types.

**A small review budget catches most fraud.** Averaged over five folds, reviewing the riskiest 5% of postings catches
61% of fraud, and 59% of the postings reviewed are fraudulent; the riskiest 20% catches 83%. Random review of 5% would
catch 5%. With tier cut-offs fixed from cross-validated training scores, the High tier (5% of postings) holds 60% of
fraud, Medium (15%) 19% and Low (80%) 21%.

**Context-aware classifier.** [PENDING: one sentence once the Colab run is done, e.g. "Fine-tuning
Qwen2.5-0.5B-Instruct with LoRA raised PR-AUC on unseen operations from X (zero-shot) to Y, compared with 0.68 for the
linear SVM."]

## Draft: additions to 3. Methodology

Add these three short subsections at the end of section 3, after "Fraud-risk scoring". Same heading style as the
existing subsections.

**Handling class imbalance**

With only 4.8% of postings fraudulent, we compared five ways of handling imbalance for the linear SVM and logistic
regression: no correction, class weights, random oversampling, the Synthetic Minority Over-sampling Technique (SMOTE),
and SMOTE combined with class weights. SMOTE creates synthetic fraudulent examples by interpolating between a fraudulent
posting and its nearest fraudulent neighbours in TF-IDF space. Resampling was applied only to the training part of each
fold, after feature extraction, so no synthetic or duplicated postings reached validation or test data. Using the same
group-aware cross-validation, we tuned the regularisation strength, the target fraud-to-legitimate ratio (0.1 to 1.0)
and SMOTE's number of neighbours (3, 5 or 10), 180 settings in total. For every model we report precision, recall and
F1 at the default decision threshold, at an F1-optimal threshold chosen on out-of-fold training scores, and at the 5%
review budget.

**Context-aware classifier**

TF-IDF treats a posting as a bag of words and ignores word order and meaning. To test whether a model that reads
postings in context generalises better to new scam operations, we fine-tuned a decoder-only language model,
Qwen2.5-0.5B-Instruct, with Low-Rank Adaptation (LoRA), which trains small adapter matrices (about 1% of the weights)
instead of the full model. Each posting, with its metadata written as a short line of text, was presented as a chat
prompt, and the model was trained to generate the label as text ("fraudulent" or "legitimate"), with the loss computed
only on the answer. The probability of generating "fraudulent" served as the ranking score, so results are directly
comparable with the other models. The model used the same group-aware test fold, a validation set of held-out
operations for tuning (LoRA rank, learning rate and the ratio of legitimate to fraudulent training postings), and was
compared with the same model used zero-shot.

**Decision-support tool**

To show how moderators would use the results, we built a Gradio interface. For a pasted posting it first checks for a
match with the 73 known scam rings (shared company profile, contact details, or a description at least 90% similar),
then reports the 0–100 risk score, the review tier and the words and fields that raised or lowered the score, using the
interpretable logistic regression model. A built-in check confirms the tool's preprocessing reproduces the training
features exactly.

## Draft: small edits elsewhere

### 1. Executive Summary (add one sentence)

At the end of the third paragraph, after "...shared by many separate operations.", add:

> Rebalancing the training data with SMOTE or oversampling did not improve detection; it only shifted the balance
> between precision and recall, which a platform controls more directly through its review budget. [Add when
> available: "A Qwen language model fine-tuned with LoRA reached a PR-AUC of Y on unseen operations."]

At the end of the fourth paragraph, add:

> We packaged both layers in a Gradio tool that checks a posting against known scam rings, scores its risk and
> explains the score.

### 2. Managerial Implications, "Use the risk score to prioritize human review"

After "...so automatic removal would also affect real employers.", add:

> The review budget, not the training method, sets this trade-off: rebalancing the data with SMOTE changed which
> postings crossed the default threshold but not how well fraud was ranked. Our Gradio prototype shows the workflow
> moderators would see: a ring check, a risk tier and the phrases behind each score.

### 3. Future Directions, "Try richer text representations"

Replace the current sentence with:

> **Scale up context-aware models.** Our LoRA-tuned Qwen model [result]. Larger language models, more training postings
> and newer data, evaluated with the same group split, would show whether reading postings in context helps against
> reworded scams that keyword features miss.

### 4. Limitations (optional, one sentence)

Under "Interpretation is not fully free of ring-specific terms", the app's deployed model is trained on all postings,
so company names can still appear among its explanations. If space allows:

> The deployed prototype is retrained on all postings, so some company-specific terms still appear in its explanations.

## Fitting into 5 pages

The report is about 14,100 characters now. This draft adds about 6,700, so the total would be roughly 20,800. In the
report's format (Times New Roman, 12 pt paragraph spacing) that is likely **slightly over 5 pages**. Check the page
count after pasting, then cut in this order until it fits.

| Cut | Saves | Why it is safe |
| --- | --- | --- |
| Managerial Implications: shorten each of the four recommendations to 2–3 sentences (several numbers now appear in Key Results) | about 1,000 characters | Numbers move to section 4 instead of being repeated |
| Limitations: merge "Results vary across test folds" and "Some scams still look low-risk" into one item; skip the optional prototype sentence | about 450 | Same point about variance and misses |
| Methodology, "Supervised classification": drop the second sentence listing each model's strength (now in the Key Results table) | about 350 | Already shown in the table |
| Problem Description: shorten "Platforms and brands bear the cost" to two sentences | about 200 | Course fit is also made in the Executive Summary |
| Key Results: drop the field-ablation clause ("removing one field at a time...") | about 130 | Detail, not a finding |

Do not shrink the font or margins to fit; cut words instead.

## Sources

All numbers come from this repo:

- `results/group_split_summary.json`, `results/network_scam_rings.csv`: network and scam rings
- `results/group_split_exp1_all_folds.csv`, `results/extra_exp_outer_folds.csv`, `results/extra_exp_field_ablation.csv`: signal source, five-fold model results, field ablation
- `results/random_vs_group_split.csv`, `results/group_split_exp2.csv`: random vs group split, tuned settings
- `results/smote_test_precision_recall.csv`, `results/smote_outer_folds.csv`, `results/smote_grid_all_settings.csv`: SMOTE and precision/recall
- `results/group_split_exp3_robust_vocab.csv`, `results/group_split_top_fraud_features.csv`: vocabulary check, fraud signals
- `results/nmf_fraud_archetypes.csv`: fraud types
- `results/group_split_risk_tiers_summary.csv`, `results/group_split_review_budget.csv`: review budget and tiers
- `docs/feedback_round.md`, `app/README.md`: summary of the feedback-round work
