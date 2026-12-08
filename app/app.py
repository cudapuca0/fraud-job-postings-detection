"""Job-posting fraud checker: Gradio interface for the project's classifier.

Run from the repo root:
    python app/train_app_model.py     # once, builds app/model.joblib (about 5 min)
    python app/app.py                 # opens http://127.0.0.1:7860   (add --share for a public link, e.g. in class)

What it shows for a posting (the project's two-layer recommendation):
  1. Known-ring check: does it share a company profile, email/phone or near-identical description with one of the
     73 known scam rings?
  2. Risk score 0-100 and tier (High = top 5%, Medium = next 15%, Low = bottom 80%), from the tuned logistic
     regression, plus the words and fields that pushed the score up or down.
Decision support only: a moderator makes the final call.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import gradio as gr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F

B = joblib.load(HERE / "model.joblib")
MODEL, NAMES, COEFS = B["model"], B["feature_names"], B["coefs"]
REF, CUT, RINGS = B["reference_scores"], B["cutoffs"], B["rings"]
EXAMPLES = pd.read_csv(HERE / "examples.csv") if (HERE / "examples.csv").exists() else None

EMPLOYMENT = ["", "Full-time", "Part-time", "Contract", "Temporary", "Other"]
EXPERIENCE = ["", "Internship", "Entry level", "Associate", "Mid-Senior level", "Director", "Executive", "Not Applicable"]
EDUCATION = ["", "High School or equivalent", "Some College Coursework Completed", "Associate Degree",
             "Bachelor's Degree", "Master's Degree", "Doctorate", "Professional", "Vocational", "Certification",
             "Unspecified"]
FIELDS = ["title", "location", "department", "salary_range", "company_profile", "description", "requirements",
          "benefits", "employment_type", "required_experience", "required_education", "industry", "function",
          "has_company_logo", "has_questions", "telecommuting"]


def pretty(name, z=0.0):
    kind, _, feat = name.partition("__")
    if kind == "text_stats":   # standardised counts: say which direction this posting is
        field = feat.replace("len_", "").replace("n_", "").replace("_", " ")
        if feat.startswith("len_"):
            return f"{'short' if z < 0 else 'long'} {field}"
        return f"{'few' if z < 0 else 'many'} {field.replace('url', 'links').replace('email', 'emails').replace('phone', 'phone numbers')}"
    if kind == "tfidf":
        return f'word "{feat}"'
    if kind == "flags":
        return {"has_company_logo": "has a company logo", "has_questions": "has screening questions",
                "telecommuting": "remote job", "has_salary": "salary listed"}.get(
            feat, feat.replace("missing_", "no ").replace("_", " ") + (" given" if feat.startswith("missing_") else ""))
    if kind == "cat":
        col, _, val = feat.rpartition("_")
        return f"{col.replace('_', ' ')}: {val}"
    return feat.replace("len_", "length of ").replace("n_", "number of ").replace("_", " ")


def ring_check(row):
    hits = []
    prof = F.norm_space(row.get("company_profile"))
    if prof and prof in RINGS["profile_map"]:
        hits.append((RINGS["profile_map"][prof], "same company profile"))
    text = " ".join(str(row.get(c) or "") for c in F.TEXT_FIELDS)
    for cid in F.contacts(text):
        if cid in RINGS["contact_map"]:
            hits.append((RINGS["contact_map"][cid], "same email or phone"))
    desc = F.norm_space(row.get("description"))
    if len(desc.split()) >= 20 and RINGS["desc_matrix"].shape[0]:
        sims = (RINGS["desc_matrix"] @ RINGS["desc_vectorizer"].transform([desc]).T).toarray().ravel()
        if sims.max() >= 0.9:
            hits.append((RINGS["desc_ops"][int(sims.argmax())], f"near-identical description ({sims.max():.0%} similar)"))
    if not hits:
        return "### Layer 1 · Known scam rings\nNo match with the 73 known scam rings."
    seen, lines = set(), []
    for op, why in hits:
        if (op, why) in seen:
            continue
        seen.add((op, why))
        lines.append(f"- **{why}** as ring #{op} ({RINGS['size'].get(op, '?')} postings, e.g. "
                     f"\"{RINGS['label'].get(op, '')}\")")
    return "### Layer 1 · Known scam rings\n⚠️ **Matches a known scam ring: hold for review.**\n" + "\n".join(lines)


def explain(X):
    Z = MODEL.named_steps["features"].transform(X)
    z = Z.toarray().ravel() if hasattr(Z, "toarray") else np.asarray(Z).ravel()
    contrib = z * COEFS
    order = np.argsort(contrib)
    up = [(pretty(NAMES[i], z[i]), round(float(contrib[i]), 2)) for i in order[::-1][:8] if contrib[i] > 0]
    down = [(pretty(NAMES[i], z[i]), round(float(contrib[i]), 2)) for i in order[:5] if contrib[i] < 0]
    return (pd.DataFrame(up, columns=["pushes towards FRAUD", "weight"]),
            pd.DataFrame(down, columns=["pushes towards LEGITIMATE", "weight"]))


def score(*values):
    row = dict(zip(FIELDS, values))
    for c in ["has_company_logo", "has_questions", "telecommuting"]:
        row[c] = int(bool(row[c]))
    if not (row.get("title") or row.get("description")):
        raise gr.Error("Enter at least a title or a description.")
    X = F.prepare(pd.DataFrame([row]))[F.FEATURE_COLS]
    p = float(MODEL.predict_proba(X)[0, 1])
    risk = round(100 * np.searchsorted(REF, p, side="right") / len(REF), 1)
    if p >= CUT["high"]:
        tier = "🔴 HIGH: hold for moderator review (riskiest 5%)"
    elif p >= CUT["medium"]:
        tier = "🟠 MEDIUM: spot-check (next 15%)"
    else:
        tier = "🟢 LOW: publish (bottom 80%)"
    up, down = explain(X)
    head = (f"### Layer 2 · Risk score: **{risk:.0f} / 100**\n{tier}\n\n"
            f"Riskier than {min(risk, 99.9):.1f}% of postings in the dataset · model probability of fraud {p:.2f}")
    return ring_check(row), head, up, down


with gr.Blocks(title="Job posting fraud checker") as demo:
    gr.Markdown("# Job posting fraud checker\nPaste a job posting to see whether it matches a known scam ring and "
                "how risky it looks. **Decision support only: a moderator makes the final call.**")
    with gr.Row():
        with gr.Column(scale=3):
            title = gr.Textbox(label="Job title")
            company_profile = gr.Textbox(label="Company profile", lines=3)
            description = gr.Textbox(label="Description", lines=6)
            requirements = gr.Textbox(label="Requirements", lines=3)
            benefits = gr.Textbox(label="Benefits", lines=2)
        with gr.Column(scale=2):
            location = gr.Textbox(label="Location (country, region, city)", placeholder="US, NY, New York")
            department = gr.Textbox(label="Department")
            salary_range = gr.Textbox(label="Salary range (leave empty if not listed)")
            employment_type = gr.Dropdown(EMPLOYMENT, label="Employment type", value="")
            required_experience = gr.Dropdown(EXPERIENCE, label="Required experience", value="")
            required_education = gr.Dropdown(EDUCATION, label="Required education", value="")
            industry = gr.Textbox(label="Industry", placeholder="e.g. Oil & Energy")
            function = gr.Textbox(label="Function", placeholder="e.g. Administrative")
            has_company_logo = gr.Checkbox(label="Has company logo")
            has_questions = gr.Checkbox(label="Has screening questions")
            telecommuting = gr.Checkbox(label="Remote / telecommuting")
    inputs = [title, location, department, salary_range, company_profile, description, requirements, benefits,
              employment_type, required_experience, required_education, industry, function,
              has_company_logo, has_questions, telecommuting]
    btn = gr.Button("Check posting", variant="primary")
    ring_md = gr.Markdown()
    risk_md = gr.Markdown()
    with gr.Row():
        up_tbl = gr.Dataframe(label="Why: signals pushing towards fraud", interactive=False)
        down_tbl = gr.Dataframe(label="Signals pushing towards legitimate", interactive=False)
    btn.click(score, inputs=inputs, outputs=[ring_md, risk_md, up_tbl, down_tbl], api_name="score")
    if EXAMPLES is not None:
        ex = EXAMPLES.fillna("")
        rows = [[r[f] if f not in ("has_company_logo", "has_questions", "telecommuting") else bool(r[f]) for f in FIELDS]
                for _, r in ex.iterrows()]
        gr.Examples(rows, inputs=inputs, label="Example postings from the dataset (click one, then Check posting)")
    gr.Markdown(f"Model: tuned logistic regression on TF-IDF + metadata, trained on {B['info']['trained_on']:,} "
                f"EMSCAD postings (2012-2014). Tested on unseen scam operations: PR-AUC 0.66; reviewing the riskiest 5% "
                f"catches about 6 in 10 scams. Scores are a ranking aid, not proof of fraud.")

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
