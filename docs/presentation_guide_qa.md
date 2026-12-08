# Presentation guide: what each slide says, and Q&A prep

Daniel (with Claude), first written 2026-12-01, updated 2026-12-08 for the feedback round.
Live version: https://claude.ai/artifact/BGXtEzcUExe3FVUUSVPhKe · Full speaker scripts are in the Google Slides
speaker notes; this file has each slide's message and the Q&A prep.

## Before you rehearse

The brief allows **8–10 slides** and **10 minutes maximum**.

- **The deck had 12 slides** (check the current count). Slides 9 and 10 were both titled "Risk score in practice";
  merging them and counting the Thank-you slide as part of Q&A gets to 10. If a Gradio demo slide is added, it should
  replace the duplicate risk-score slide, not add to the count.
- **Speaking time was about 11 min 15 s** by the speaker-note timings (45 s + 1:00 + 45 s + 1:00 + 1:05 + 1:25 + 1:00
  + 1:00 + 1:00 + 1:00 + 1:15). Merging slides 9 and 10 saves about a minute; trimming slide 6 to about 1:05 brings the
  total under 10 minutes.
- **Say which numbers you mean.** The slides use five-fold averages (SVM 0.63; top 5% catches 61%, top 20% catches
  83%); the test fold gives 0.68, 66.5% and 91%. Both are correct and both are now in the repo
  (`results/extra_exp_outer_folds.csv`, `results/group_split_review_budget.csv`).

## Slide by slide: the one message

| # | Slide | Speaker · time | Message |
| --- | --- | --- | --- |
| 1 | Spotting fake job postings | Daniel · 45 s | Two-thirds of fake postings come from repeat scam operations; we built a risk score that tells moderators which postings to check first |
| 2 | The problem | Daniel · 1:00 | Platforms cannot check every posting, so they need to know which to check first; rank, do not auto-remove |
| 3 | Inside the dataset | Alex · 45 s | 17,880 postings, only 4.8% fake, so accuracy is useless and we use PR-AUC |
| 4 | Our approach | Julia · 1:00 | Pipeline combining three course techniques: network analysis, supervised classification, NMF topic modelling |
| 5 | Where the signal is | Katerina · 1:05 | Text carries most of the signal; adding metadata helps in 4 of 5 folds (metadata 0.34, text 0.54, both 0.58) |
| 6 | Experiments and tuning | Katerina · 1:25 | Random splits overstated every model; honest best is the linear SVM at 0.68 on the test fold (0.63 over 5 folds) |
| 7 | Identifying fraud signals | Julia · 1:00 | The strongest signals (administrative, data entry, apply using link, earn, money) are shared by many scam operations: fraud language, not company names |
| 8 | Fraud patterns | Mia · 1:00 | NMF finds clear fraud types; 67% of fraud comes from 73 repeat scam rings; both methods agree |
| 9–10 | Risk score in practice (merge) | Mia · 1:00 | Reviewing the riskiest 5% catches about 6 in 10 scams; three tiers set the workload; 1 in 5 scams still lands in Low |
| 11 | Recommendations | Alex · 1:15 | Two layers (match known rings, then score and review), set the review budget to capacity, be open about limitations |
| 12 | Thank you, questions | Team | Flag known scam rings instantly, and let the risk score send the riskiest postings to human review |

## Likely questions and answers

Short answers first; add a detail only if they push. Numbers are group-split (unseen scam operations) unless stated.

### Problem and course fit

**Q: How does this fit a social media management course for retail?** Job boards like LinkedIn and Indeed are social
platforms full of user-generated posts, and scammers also reach victims through social media ads and messaging apps.
For the platform, user trust is the product, so a fake posting is like a defective product on the shelf. We also used
course techniques directly: text analytics and network analysis.

**Q: Why not just block suspicious postings automatically?** Wrongly removing a real employer's ad costs the platform
revenue and trust. The score ranks postings so moderators look at the riskiest first, and a person makes the final
call.

**Q: Isn't the data too old (2012–2014)?** Yes, it is a limitation. Scam wording changes, so a platform would retrain
on its own recent postings. The method (ring matching, group-aware testing, a ranked review queue) carries over even if
the vocabulary changes.

**Q: Where do the labels come from?** Workable's own staff manually annotated every posting, using suspicious account
activity, false contact or company information and candidate complaints (Vidros et al., 2017, the EMSCAD paper).

### Data and metrics

**Q: Why PR-AUC instead of accuracy?** Only 4.8% of postings are fake, so a model that calls everything real is 95%
accurate and catches nothing. PR-AUC measures how well the model ranks the fake postings above the real ones. A random
ranking scores about 0.05.

**Q: Is 0.68 good?** Yes for this setting: random is about 0.05, and the score is measured only on scam operations the
model has never seen, which is the hard, realistic case. Reviewing the riskiest 5% catches about 6 in 10 scams, about
12 times better than random spot-checks.

**Q: Why did your score drop from 0.97 to 0.68?** Scammers post the same ad many times. With a random split, 70% of
fake test postings had a copy from the same ring in training, so the model was recognising rings. When we kept each
ring entirely in training or entirely in test, the honest score was 0.68.

**Q: Other studies on this dataset report 95%+. Why is yours lower?** Most use a random split, which mixes copies of
the same scam ring into training and test. Our result suggests those numbers are inflated in the same way; finding
that is one of our contributions.

**Q: What are your precision and recall?** For the linear SVM on unseen operations: at its default threshold,
precision 0.77 and recall 0.51; in the riskiest 5%, precision 0.64 and recall 0.67. The full table for all four models
is in `docs/feedback_round.md`.

### Method

**Q: How did you define a scam ring or operation?** We linked two postings if they share a company profile, an email,
a phone number, or a near-identical description (TF-IDF cosine similarity of 0.9 or more). Each connected group is one
operation; an all-fraud operation with 2+ postings is a scam ring. We found 73 rings, and 67% of fraud belongs to
repeat operations.

**Q: Why not link by URL as well?** A few generic URL placeholders appear in thousands of postings, so linking by URL
merged about a third of the dataset into one group, which is meaningless.

**Q: What is StratifiedGroupKFold?** Cross-validation that keeps each group (here, each scam operation) in a single
fold, and keeps the fraud rate about the same in every fold. We used it for the final test split and inside every
tuning run.

**Q: How did you tune the models?** Grid search over 26 settings with five-fold group cross-validation, scoring
PR-AUC. We tuned C (how tightly the model fits), class weighting (whether rare fraud counts more), n-grams, Naive Bayes
smoothing and random forest leaf size. The model was picked on cross-validation score; the test set was used once.

**Q: What does C do?** It sets the trade-off between fitting the training data closely and keeping the model simple. A
high C can memorise quirks like a company name; a low C may miss real patterns. Grid search picked C = 1 for the SVM
and C = 10 for logistic regression.

**Q: Did you try SMOTE?** Yes, with oversampling only inside training folds, 180 tuned settings. SMOTE, random
oversampling, class weights and no correction ranked postings almost identically (SVM PR-AUC 0.682–0.686; 0.634 vs
0.634 over five folds). They only moved the precision/recall trade-off at the default threshold, which a platform
controls more directly by choosing its review budget.

### Models

**Q: Why these four models?** They span the main text-classification families: logistic regression (interpretable
baseline), linear SVM (strong on sparse text), Complement Naive Bayes (built for imbalanced text) and random forest
(captures combinations of signals). That let us test whether complexity helps. It did not: the linear models held up
best.

**Q: Did you try a language model / deep learning?** Yes: we fine-tuned Qwen2.5-0.5B-Instruct with LoRA to generate
the label as text, on the same group split, compared with the zero-shot model. [Add the result once the Colab run is
done.] It needs a GPU and is harder to explain to moderators, which is why the interpretable linear model remains our
recommendation unless the language model is clearly better.

**Q: Why recommend logistic regression if the SVM scored higher?** The gap is 0.01–0.02, well inside the fold-to-fold
variation, and logistic regression shows which words drove each flag. For a tool that holds back job ads, being able
to explain each decision matters.

**Q: Why did random forest and Naive Bayes drop the most?** They leaned more on memorising specific rings: random
forest can build very specific rules, and Naive Bayes trusts rare words heavily. When the rings were new, those rules
stopped working. The forest's default threshold flags almost nothing on new operations (recall 0.05).

### Results

**Q: Does the model just learn company names?** We checked. Some top words were company names used by one ring.
Removing every word used by fewer than 3 operations dropped a third of the vocabulary, and PR-AUC moved only from 0.682
to 0.679. The remaining signals (data entry, earn, money, apply using link) are shared by dozens of rings.

**Q: Text or metadata, which matters more?** Text carries most of the signal (0.54 averaged over folds vs 0.34 for
metadata), but combining them is best (0.58) and wins in 4 of 5 folds. Metadata matters for new scammers because it
cannot memorise a company.

**Q: Why do results vary so much between folds?** A few large rings make up much of each test fold, so the score
depends on which rings land there. The SVM ranges from 0.42 to 0.82, averaging 0.63. We report the range rather than
one number.

**Q: What about the fraud that lands in the low-risk tier?** About 1 in 5 scams scores Low. That is why ring matching
runs on every posting, and user reports still matter.

### Business use

**Q: How would a platform use this?** Two layers. First, flag any new posting that shares contact details or copied
text with a known ring. Second, score every posting and send the riskiest to human review. The platform sets the
review percentage to match its moderator capacity. Our Gradio app shows exactly this workflow.

**Q: How would the ring list stay up to date?** Every posting a moderator confirms as fraud adds its email, phone,
company profile and text to the ring database, so the list grows as moderators work. Those decisions can also be used
to retrain the model.

**Q: Would this unfairly flag small legitimate employers?** Possibly. A missing logo or salary pushes the score up and
is more common for small firms. That is one reason a human makes the final call, and our report suggests auditing flag
rates by employer size.

## Who takes which question

The person who presented that part answers first; anyone can add one sentence after.

| Topic | First to answer | Backup |
| --- | --- | --- |
| Course fit, why it matters, auto-removal | Daniel | Alex |
| Dataset, labels, PR-AUC, data age | Alex | Katerina |
| Scam rings, group split, why the score dropped | Julia | Alex |
| Models, tuning, C, SMOTE, precision/recall | Katerina | Julia |
| Qwen + LoRA, Gradio app | whoever runs the Colab notebook / demo | Daniel |
| Fraud language, company names, Experiment 3 | Julia | Mia |
| Fraud types, risk tiers, review budget | Mia | Katerina |
| Recommendations, ring list, fairness, limitations | Alex | Daniel |
