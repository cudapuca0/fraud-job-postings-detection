# %% [markdown]
# # Context-aware classifier: fine-tuning Qwen with LoRA to write the label
#
# Instructor feedback: *"Try a context aware classifier. You can fine-tune a decoder-only language model (like QWEN
# that we used in class) with LoRA on labeled classification data and train it to generate the class label as text."*
#
# **Why this is different from TF-IDF.** TF-IDF counts words and ignores their order and meaning, so "no experience
# needed, earn from home" and "home office experience needed" look alike. A language model reads the whole posting in
# context. If scammers rewrite their wording, a model that understands meaning may still recognise the pitch.
#
# **What this notebook does**
# 1. Loads the postings and the **same group-aware split** as the rest of the project
#    (`data/group_split_assignments.csv`, written by `notebooks/smote_precision_recall.py`): the test fold contains only
#    scam operations never seen in training.
# 2. Turns each posting into a chat prompt and teaches **Qwen2.5-0.5B-Instruct** to answer with one word,
#    `fraudulent` or `legitimate`. Only small **LoRA** adapter matrices are trained (about 1% of the weights).
# 3. Scores the zero-shot model (no training) and the fine-tuned model on the test fold, with the same metrics as the
#    rest of the project: PR-AUC, ROC-AUC, precision / recall / F1, and fraud caught in the riskiest 5%.
# 4. Optional: a small hyperparameter search (LoRA rank, learning rate, negative:positive ratio) on a held-out
#    validation set of operations.
#
# **How to run:** Google Colab → Runtime → Change runtime type → **T4 GPU**. Upload `fake_job_postings.csv` and
# `group_split_assignments.csv` when asked (or put them in Drive). Run all: about 30-45 minutes on a free T4.
#
# The score used for ranking is the model's probability of writing `fraudulent` rather than `legitimate`, read from
# the first answer token. The model still generates the label as text; the probability just lets us rank postings and
# compute PR-AUC like for the other models.

# %%
# %pip install -q "transformers>=4.44" "peft>=0.12" "accelerate>=0.33"

# %%
import os, re, json, math, time, random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score, f1_score,
                             precision_recall_curve)
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
print("device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
assert DEVICE == "cuda", "Switch the Colab runtime to a GPU (Runtime > Change runtime type > T4 GPU)."

# ---- settings (the defaults are the configuration we report; see section 6 for the search) ----
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"   # swap for the Qwen version used in class if different
MAX_LEN = 512          # prompt tokens per posting (title + metadata + the start of each text field)
NEG_PER_POS = 3        # legitimate postings sampled per fraudulent one for training (undersampling)
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LR, EPOCHS, BATCH, GRAD_ACC = 2e-4, 2, 8, 2
REVIEW_BUDGET = 0.05
OUT = "results"; os.makedirs(OUT, exist_ok=True)

# %% [markdown]
# ## 1. Data and the group-aware split

# %%
def find(name):
    for p in [name, f"data/{name}", f"/content/{name}", f"/content/drive/MyDrive/{name}"]:
        if os.path.exists(p):
            return p
    try:
        from google.colab import files
        print(f"Upload {name}"); files.upload()
        return name
    except ImportError:
        raise FileNotFoundError(name)

df = pd.read_csv(find("fake_job_postings.csv"))
split = pd.read_csv(find("group_split_assignments.csv"))
df = df.merge(split[["job_id", "operation", "split"]], on="job_id", validate="one_to_one")
print(df["split"].value_counts().to_dict(), "| fraud rate:", round(df["fraudulent"].mean(), 3))

# %% [markdown]
# ## 2. From posting to prompt
# The prompt keeps the metadata (logo, salary, remote, industry…) as a short line of text, so the language model sees
# both signals the earlier experiments found useful. EMSCAD's hashed placeholders become readable tags.

# %%
def clean(s, limit_words):
    if not isinstance(s, str) or not s.strip():
        return "(not provided)"
    s = re.sub(r"#URL_[^#\s]*#", "[link]", s)
    s = re.sub(r"#EMAIL_[^#\s]*#", "[email]", s)
    s = re.sub(r"#PHONE_[^#\s]*#", "[phone]", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    words = re.sub(r"\s+", " ", s).strip().split(" ")
    return " ".join(words[:limit_words]) + (" …" if len(words) > limit_words else "")

def yn(v):
    return "yes" if v == 1 else "no"

def posting_text(r):
    meta = (f"Location: {clean(r['location'], 8)} | Employment: {clean(r['employment_type'], 4)} | "
            f"Industry: {clean(r['industry'], 6)} | Function: {clean(r['function'], 6)} | "
            f"Salary listed: {yn(int(isinstance(r['salary_range'], str)))} | Company logo: {yn(r['has_company_logo'])} | "
            f"Screening questions: {yn(r['has_questions'])} | Remote: {yn(r['telecommuting'])}")
    return (f"Title: {clean(r['title'], 20)}\n{meta}\n"
            f"Company profile: {clean(r['company_profile'], 60)}\n"
            f"Description: {clean(r['description'], 160)}\n"
            f"Requirements: {clean(r['requirements'], 50)}\n"
            f"Benefits: {clean(r['benefits'], 30)}")

SYSTEM = ("You are a trust-and-safety analyst at a job platform. Decide whether a job posting is a scam. "
          "Answer with exactly one word: fraudulent or legitimate.")
LABELS = {1: "fraudulent", 0: "legitimate"}

df["prompt_text"] = df.apply(posting_text, axis=1)
print(df["prompt_text"].iloc[0][:600])

# %% [markdown]
# ## 3. Tokenizer, model, and how a prediction is scored

# %%
tok = AutoTokenizer.from_pretrained(MODEL_ID)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def chat_prompt(text):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Job posting:\n{text}\n\nIs this posting fraudulent or legitimate?"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def encode_prompt(text):
    ids = tok(chat_prompt(text), add_special_tokens=False)["input_ids"]
    if len(ids) > MAX_LEN:                    # keep the chat header/footer, trim the middle of the posting
        ids = ids[: MAX_LEN - 40] + ids[-40:]
    return ids

FRAUD_ID = tok(LABELS[1], add_special_tokens=False)["input_ids"][0]
LEGIT_ID = tok(LABELS[0], add_special_tokens=False)["input_ids"][0]
assert FRAUD_ID != LEGIT_ID, "the two labels must start with different tokens"
print("first answer tokens:", tok.decode([FRAUD_ID]), "|", tok.decode([LEGIT_ID]))

def load_base(dtype=DTYPE):
    m = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(DEVICE)
    m.config.use_cache = False
    return m

@torch.no_grad()
def fraud_probability(model, texts, batch=16):
    """P(first answer token = 'fraudulent' | prompt), renormalised over the two label tokens."""
    model.eval(); out = []
    enc_all = [encode_prompt(t) for t in texts]
    for i in range(0, len(enc_all), batch):
        chunk = enc_all[i:i + batch]
        L = max(len(c) for c in chunk)
        ids = torch.tensor([[tok.pad_token_id] * (L - len(c)) + c for c in chunk], device=DEVICE)
        mask = torch.tensor([[0] * (L - len(c)) + [1] * len(c) for c in chunk], device=DEVICE)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, -1, :].float()
        two = torch.stack([logits[:, LEGIT_ID], logits[:, FRAUD_ID]], dim=1)
        out.append(torch.softmax(two, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out)

@torch.no_grad()
def generate_labels(model, texts, max_new_tokens=4):
    """The model writes its answer as text (used to show examples and to check it matches the scored label)."""
    model.eval(); answers = []
    for t in texts:
        ids = torch.tensor([encode_prompt(t)], device=DEVICE)
        gen = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tok.pad_token_id)
        answers.append(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip())
    return answers

def metrics(y_true, p, threshold=0.5):
    flag = p >= threshold
    k = int(round(REVIEW_BUDGET * len(p))); top = np.argsort(-p)[:k]
    return {"pr_auc": average_precision_score(y_true, p), "roc_auc": roc_auc_score(y_true, p),
            "precision": precision_score(y_true, flag, zero_division=0),
            "recall": recall_score(y_true, flag, zero_division=0), "f1": f1_score(y_true, flag, zero_division=0),
            "top5_recall": y_true[top].sum() / y_true.sum(), "top5_precision": y_true[top].mean()}

# %% [markdown]
# ## 4. Training and validation sets
# * Test = the project's held-out group fold (3,576 postings, unseen scam operations). Touched only in section 7.
# * Validation = 10% of the training *operations*, held out the same way, for choosing settings.
# * Training = all fraudulent training postings plus `NEG_PER_POS` legitimate ones per fraud posting
#   (undersampling the majority class, so the model sees enough scams; this is the LLM counterpart of SMOTE/class
#   weights).

# %%
train_all = df[df.split == "train"].reset_index(drop=True)
test = df[df.split == "test"].reset_index(drop=True)
gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
fit_idx, val_idx = next(gss.split(train_all, train_all["fraudulent"], train_all["operation"]))
fit_pool, val = train_all.iloc[fit_idx], train_all.iloc[val_idx].reset_index(drop=True)
assert not set(fit_pool.operation) & set(val.operation) and not set(train_all.operation) & set(test.operation)

def balanced_sample(pool, neg_per_pos, seed=SEED):
    pos = pool[pool.fraudulent == 1]
    neg = pool[pool.fraudulent == 0].sample(n=min(len(pool) - len(pos), neg_per_pos * len(pos)), random_state=seed)
    return pd.concat([pos, neg]).sample(frac=1, random_state=seed).reset_index(drop=True)

train_set = balanced_sample(fit_pool, NEG_PER_POS)
print(f"train {len(train_set):,} ({train_set.fraudulent.mean():.0%} fraud) · validation {len(val):,} "
      f"({val.fraudulent.mean():.1%} fraud) · test {len(test):,} ({test.fraudulent.mean():.1%} fraud)")

class LabelDataset(Dataset):
    """Prompt + answer; the loss is computed only on the answer tokens (the label written as text)."""
    def __init__(self, frame):
        self.items = []
        for t, y in zip(frame["prompt_text"], frame["fraudulent"]):
            p = encode_prompt(t)
            a = tok(LABELS[int(y)] + tok.eos_token, add_special_tokens=False)["input_ids"]
            self.items.append((p + a, [-100] * len(p) + a))
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.items[i]

def collate(batch):
    L = max(len(x) for x, _ in batch)
    ids = [[tok.pad_token_id] * (L - len(x)) + x for x, _ in batch]
    lab = [[-100] * (L - len(y)) + y for _, y in batch]
    att = [[0] * (L - len(x)) + [1] * len(x) for x, _ in batch]
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}

# %% [markdown]
# ## 5. Zero-shot baseline (no fine-tuning)
# How well does Qwen do just from the instruction? This shows what the fine-tuning adds.

# %%
t0 = time.time()
base = load_base()
p_zero = fraud_probability(base, test["prompt_text"].tolist())
zero = metrics(test["fraudulent"].values, p_zero)
print(f"zero-shot ({(time.time() - t0) / 60:.1f} min):", {k: round(v, 3) for k, v in zero.items()})
del base; torch.cuda.empty_cache()

# %% [markdown]
# ## 6. Fine-tuning with LoRA (and an optional hyperparameter search on the validation set)

# %%
def train_lora(train_frame, r=LORA_R, alpha=LORA_ALPHA, lr=LR, epochs=EPOCHS, verbose=True):
    model = load_base(torch.float32)   # float32 master weights; the forward pass runs in half precision (autocast)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=LORA_DROPOUT, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    if verbose:
        model.print_trainable_parameters()
    loader = DataLoader(LabelDataset(train_frame), batch_size=BATCH, shuffle=True, collate_fn=collate)
    steps = math.ceil(len(loader) / GRAD_ACC) * epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    scaler = torch.cuda.amp.GradScaler(enabled=(DTYPE == torch.float16))   # T4 has no bfloat16
    model.train(); step = 0
    for ep in range(epochs):
        for i, b in enumerate(loader):
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.autocast("cuda", dtype=DTYPE):
                loss = model(**b).loss / GRAD_ACC
            scaler.scale(loss).backward()
            if (i + 1) % GRAD_ACC == 0 or i + 1 == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(); step += 1
                if verbose and step % 25 == 0:
                    print(f"epoch {ep + 1} step {step}/{steps} loss {loss.item() * GRAD_ACC:.4f}")
    model.eval()
    return model.to(DTYPE)   # half precision for fast scoring

TUNE = False   # set True to run the search below (about 4 x 8 minutes on a T4)
search = []
if TUNE:
    for r_, lr_, npp in [(8, 1e-4, 3), (16, 2e-4, 3), (16, 1e-4, 3), (16, 2e-4, 6)]:
        m = train_lora(balanced_sample(fit_pool, npp), r=r_, alpha=2 * r_, lr=lr_, epochs=1, verbose=False)
        res = metrics(val["fraudulent"].values, fraud_probability(m, val["prompt_text"].tolist()))
        search.append(dict(lora_r=r_, lr=lr_, neg_per_pos=npp, **res)); print(search[-1])
        del m; torch.cuda.empty_cache()
    pd.DataFrame(search).to_csv(f"{OUT}/llm_lora_search.csv", index=False)

t0 = time.time()
model = train_lora(train_set)
print(f"training took {(time.time() - t0) / 60:.1f} min")
p_val = fraud_probability(model, val["prompt_text"].tolist())
print("validation:", {k: round(v, 3) for k, v in metrics(val["fraudulent"].values, p_val).items()})

# %% [markdown]
# ## 7. Test fold: unseen scam operations
# The F1 threshold is chosen on the validation set, then applied unchanged to the test fold.

# %%
p_test = fraud_probability(model, test["prompt_text"].tolist())
y_test = test["fraudulent"].values
pv, rv, tv = precision_recall_curve(val["fraudulent"].values, p_val)
f1v = 2 * pv * rv / np.clip(pv + rv, 1e-12, None)
thr = float(tv[np.nanargmax(f1v[:-1])])

rows = [dict(model=f"{MODEL_ID.split('/')[-1]} zero-shot", threshold="0.5", **zero),
        dict(model=f"{MODEL_ID.split('/')[-1]} + LoRA", threshold="0.5", **metrics(y_test, p_test)),
        dict(model=f"{MODEL_ID.split('/')[-1]} + LoRA", threshold=f"F1-optimal on validation ({thr:.2f})",
             **metrics(y_test, p_test, thr))]
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/llm_lora_results.csv", index=False)
pd.DataFrame({"job_id": test["job_id"], "fraudulent": y_test, "p_fraud_zero_shot": p_zero,
              "p_fraud_lora": p_test}).to_csv(f"{OUT}/llm_lora_test_scores.csv", index=False)
print(res.round(3).to_string(index=False))

# The model writes the label as text: show a few test postings with their generated answers
sample = pd.concat([test[test.fraudulent == 1].sample(4, random_state=1), test[test.fraudulent == 0].sample(4, random_state=1)])
for (_, r), ans in zip(sample.iterrows(), generate_labels(model, sample["prompt_text"].tolist())):
    print(f"true: {LABELS[int(r.fraudulent)]:<11} generated: {ans:<12} | {r.title}")

# %% [markdown]
# ## 8. Compare with the TF-IDF models on the same test fold
# `results/smote_test_precision_recall.csv` comes from `notebooks/smote_precision_recall.py` (same split).

# %%
try:
    tfidf = pd.read_csv(f"{OUT}/smote_test_precision_recall.csv")
    svm = tfidf[(tfidf.model == "Linear SVM") & (tfidf.strategy == "Class weights")].iloc[0]
    print(f"Linear SVM (TF-IDF): PR-AUC {svm.pr_auc:.3f} · top-5% recall {svm.top5_recall:.3f}")
except FileNotFoundError:
    print("Copy results/smote_test_precision_recall.csv from the repo to compare.")

# Optional: save the adapter (a few MB) to reuse it, e.g. in the Gradio app
# model.save_pretrained("qwen_lora_adapter"); tok.save_pretrained("qwen_lora_adapter")
