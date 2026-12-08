"""Feature preparation shared by the app and its training script.

Mirrors the preprocessing in notebooks/group_split_setup.py exactly (train_app_model.py checks this on the full
dataset), so a posting typed into the app is turned into the same columns the model was trained on.
"""
import re
import numpy as np
import pandas as pd

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
CAT_COLS = ["employment_type", "required_experience", "required_education", "industry", "function", "country"]
BIN_COLS = ["telecommuting", "has_company_logo", "has_questions"]
MISSING_FIELDS = ["company_profile", "requirements", "benefits", "department", "salary_range",
                  "industry", "function", "required_education", "required_experience", "employment_type"]
PLACEHOLDERS = {"URL": " urltoken ", "EMAIL": " emailtoken ", "PHONE": " phonetoken "}
RAW_COLS = TEXT_FIELDS + ["location", "department", "salary_range", "employment_type", "required_experience",
                          "required_education", "industry", "function"] + BIN_COLS
META_NUM_COLS = BIN_COLS + ["has_salary"] + [f"missing_{c}" for c in MISSING_FIELDS]
TEXT_STAT_COLS = ([f"len_{c}" for c in ["company_profile", "description", "requirements", "benefits"]]
                  + [f"n_{k.lower()}" for k in PLACEHOLDERS] + ["n_caps_words", "n_money_symbols"])
FEATURE_COLS = ["text_all"] + CAT_COLS + META_NUM_COLS + TEXT_STAT_COLS


def clean_text(s):
    if not isinstance(s, str):
        return ""
    for key, tok in PLACEHOLDERS.items():
        s = re.sub(rf"#{key}_[^#\s]*#", tok, s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9$€£%\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw EMSCAD-style columns -> model feature columns (same steps as the notebooks)."""
    df = raw.copy()
    for c in RAW_COLS:
        if c not in df:
            df[c] = np.nan
    # an empty app field counts as missing, like an empty cell (NaN) in the dataset
    df = df.replace("", np.nan)
    out = pd.DataFrame(index=df.index)
    for col in TEXT_FIELDS:
        out[f"{col}_clean"] = df[col].apply(clean_text)
    out["text_all"] = out[[f"{c}_clean" for c in TEXT_FIELDS]].agg(" ".join, axis=1)
    out["country"] = df["location"].fillna("").astype(str).str.split(",").str[0].str.strip().replace("", np.nan)
    for c in BIN_COLS:
        out[c] = df[c].fillna(0).astype(int)
    out["has_salary"] = df["salary_range"].notna().astype(int)
    for col in MISSING_FIELDS:
        out[f"missing_{col}"] = df[col].isna().astype(int)
    for col in CAT_COLS:
        src = out["country"] if col == "country" else df[col]
        out[col] = src.fillna("Missing").astype(str)
    for col in ["company_profile", "description", "requirements", "benefits"]:
        out[f"len_{col}"] = np.log1p(out[f"{col}_clean"].str.split().str.len())
    raw_all = df[TEXT_FIELDS].fillna("").astype(str).agg(" ".join, axis=1)
    for key in PLACEHOLDERS:
        out[f"n_{key.lower()}"] = raw_all.str.count(rf"#{key}_")
    out["n_caps_words"] = raw_all.str.count(r"\b[A-Z]{3,}\b")
    out["n_money_symbols"] = raw_all.str.count(r"[$€£]")
    return out


def norm_space(s):
    return re.sub(r"\s+", " ", s.lower()).strip() if isinstance(s, str) else ""


def contacts(text):
    """Email / phone identifiers: EMSCAD hashes, or real addresses and numbers typed into the app."""
    text = text if isinstance(text, str) else ""
    ids = set(re.findall(r"#(?:EMAIL|PHONE)_([0-9a-f]+)#", text))
    ids |= {e.lower() for e in re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text)}
    ids |= {re.sub(r"\D", "", p) for p in re.findall(r"\+?\d[\d\s().-]{7,}\d", text)}
    return ids
