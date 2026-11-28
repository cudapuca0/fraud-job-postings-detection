# AI Prompt Log

Required deliverable: every prompt used with an AI tool, a summary of the output, and how it contributed.

| # | Date | Tool | Prompt | Summary of output | How it contributed |
|---|---|---|---|---|---|
| 1 | 2026-11-27 | Claude | Shared the assignment brief and our proposal: "eventually we will need to present this" | Suggested a 10-slide structure mapped to the rubric; flagged class imbalance (accuracy misleading) and topic fit with the course | Shaped the presentation outline and choice of evaluation metrics (PR-AUC, recall at review budget) |
| 2 | 2026-11-27 | Claude | "can you help me with the project" → chose "Analysis notebook" | Generated the full Python notebook: cleaning, text vs metadata vs combined experiment, 4 tuned models, LR coefficients, NMF topics, risk score and capture curve | Basis of `fraud_job_postings_analysis.ipynb`; team to review and adapt |
| 3 | 2026-11-27 | Claude | "should I create github repo and just drive or what?" | Recommended GitHub for code and Google Drive for report/slides/prompt log | Set up project workflow |
| 4 | 2026-11-27 | Claude | Uploaded dataset, "can do the github thingy" | Ran the notebook on EMSCAD, set up the repo structure (README, .gitignore, requirements) | Produced first real results and the repository |
| 5 | 2026-11-27 | Claude | "can you give a summary of what you have done so i can tell my team, and what needs to be done so that their llms knows" | Wrote `docs/PROJECT_STATUS.md` (status, results, known issues, to-do list, slide outline) | Team handoff and shared context for teammates' AI tools |
| 6 | 2026-11-27 | Claude | (Alex, translated from Chinese) Shared the brief, proposal and status file; asked how to raise novelty without changing the proposal | Suggested platform trust & safety framing, a posting network to find repeat scam operations, and reporting the random-vs-group-split drop as a finding | Plan for the network analysis and the group-aware split fix (task #1) |
| 7 | 2026-11-27 | Claude | (Alex) "I can add this to the model on my own, right?" + shared the repo | Recommended working in `notebooks/alex_group_split.ipynb` (team convention) and sharing new numbers before slides 5, 6, 7 and 9 are updated | Avoided conflicts with the main notebook |
| 8 | 2026-11-27 | Claude | (Alex) "Can read it now, go" | Wrote and ran `notebooks/alex_group_split.ipynb`: posting network (shared profile / description / email / phone), scam-ring table, Exp 1 and Exp 2 rerun under random vs group split, 5-fold stability check, memorisation check, vocabulary filter (Exp 3) | New figures 11–12, `results/group_split_*.csv`, `results/group_split_summary.json`; replaces the headline numbers in the report and slides |
