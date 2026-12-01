"""Forgetting scan: per-token log-retention of recurrent layers; selects natural 'amnesia' sentences.

For each candidate sentence (alpaca outputs, disjoint from bench padding pool via offset),
run [chat prefix + sentence] and record mean log-retention per token across recurrent layers/heads.
Output: json with ranked sentences (most forgetting first) and token-level stats.
usage: python -m hyb.forget_scan --model ibm-granite/granite-4.0-h-micro --out results/development/forget_hmicro.json --n 1500
"""
import argparse, json, random
import numpy as np, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from hyb.patches import CTX, install

ap = argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=1500)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
arch = install(model)
ds = load_dataset("tatsu-lab/alpaca", split="train")
rng = random.Random(123)
sents = []
for i in rng.sample(range(len(ds)), 8000):
    for s in ds[i]["output"].replace("\n", " ").split(". "):
        s = s.strip()
        if 40 <= len(s) <= 220: sents.append(s.rstrip(".") + ".")
    if len(sents) >= a.n: break
sents = sents[:a.n]
tokstat = {}
scores = []
B = 32
slow = None
for i in range(0, len(sents), B):
    batch = sents[i:i + B]
    enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False)
    CTX.reset(); CTX.active = True; CTX.record = True
    with torch.no_grad(): model(enc.input_ids.cuda(), attention_mask=enc.attention_mask.cuda())
    recs = CTX.rec; CTX.reset()
    R = torch.stack([r.float() for r in recs], 0)                     # (layers, B, L, H)
    if slow is None:  # slow (long-memory) heads: top quartile of mean log-retention per layer, fixed from 1st batch
        hm = (R * enc.attention_mask[None, :, :, None]).sum((1, 2)) / enc.attention_mask.sum()
        slow = hm >= hm.quantile(0.75, dim=1, keepdim=True)            # (layers, H)
    lr = (R * slow[:, None, None, :]).sum((0, 3)) / slow.sum()          # (B, L) mean over slow heads
    for j, s in enumerate(batch):
        n = int(enc.attention_mask[j].sum()); v = lr[j, 1:n].numpy()   # skip first token (start-up transient)
        scores.append((float(v.mean()), s))
        for t, x in zip(enc.input_ids[j, 1:n].tolist(), v.tolist()):
            st = tokstat.setdefault(t, [0.0, 0]); st[0] += x; st[1] += 1
scores.sort()
tk = sorted(((v[0] / v[1], t, v[1]) for t, v in tokstat.items() if v[1] >= 5))
out = dict(model=a.model, arch=arch, n=len(scores),
           mean_logret=float(np.mean([s for s, _ in scores])),
           sentences_most=[dict(score=s, text=t) for s, t in scores[:300]],
           sentences_least=[dict(score=s, text=t) for s, t in scores[-300:]],
           tokens_most=[dict(score=s, tok=tok.decode([t]), id=t, n=n) for s, t, n in tk[:200]])
json.dump(out, open(a.out, "w"), indent=1)
print("mean log-retention/token", out["mean_logret"], "most", scores[0][0], "least", scores[-1][0])
print("top forgetting tokens:", [x["tok"] for x in out["tokens_most"][:40]])
