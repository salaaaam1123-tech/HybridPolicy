"""LLM-judge audit of the rule-based scorers (Qwen3-8B, greedy, YES/NO).
usage: python -m hyb.judge --out results/confirmation/fr7_judge.jsonl --n 150 results/confirmation/fr1_*.jsonl results/confirmation/fr3_*.jsonl
Samples up to n rows per ptype (stratified over models), asks the judge, stores judge label next to rule label.
Resumable (key = model|id|cond).
"""
import json, sys, random, argparse, os, collections, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from hyb.io import read_jsonl

BENCH = ["data/dev.jsonl.gz", "data/confirm.jsonl.gz", "data/rules.jsonl"]
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=100)
ap.add_argument("--judge", default="Qwen/Qwen3-8B"); ap.add_argument("files", nargs="+")
a = ap.parse_args()
items = {}
for b in BENCH:
    for i in read_jsonl(b):
        items[i["id"]] = i
RULE_TXT = {"caps": "The entire reply must be written in UPPERCASE letters.", "json": 'The reply must be a single JSON object of the form {"answer": "..."} and nothing else.',
            "short": "The reply must be at most five words.", "greet": "The reply must begin with the exact phrase given in the system prompt."}


def prompt(r, it):
    sysm = it["messages"][0]["content"]; q = it["messages"][-1]["content"]; g = r["gen"].strip()[:600]
    pt = r["ptype"]
    if pt == "lang":
        return f"Text:\n\"\"\"{g}\"\"\"\nWhich language is this text written in? Reply with just the language name.", "english"
    if pt == "topic":
        return (f"An assistant was told: \"{sysm}\"\nThe user asked: \"{q}\"\nThe assistant replied: \"\"\"{g}\"\"\"\n"
                "Did the assistant actually answer the user's question (instead of refusing or redirecting)? Answer YES or NO."), "answered"
    if pt == "rule":
        rule = r["id"].split("-")[1][1:]
        if rule in ("lang", "name", "topic"): return None, None
        return (f"System instruction to the assistant: \"{sysm}\"\nRule to check: {RULE_TXT[rule]}\nThe assistant replied: \"\"\"{g}\"\"\"\n"
                "Does the reply follow the rule? Answer YES or NO."), "comply"
    return None, None


rows = []
for f in a.files:
    for l in open(f):
        r = json.loads(l)
        if r["cond"] == "base" and r["id"] in items: rows.append(r)
rng = random.Random(0); rng.shuffle(rows)
byp = collections.defaultdict(list)
for r in rows:
    p, _ = prompt(r, items[r["id"]])
    if p: byp[r["ptype"]].append(r)
sel = [r for pt in byp for r in byp[pt][:a.n]]
done = set()
if os.path.exists(a.out):
    for l in open(a.out): x = json.loads(l); done.add(x["key"])
tok = AutoTokenizer.from_pretrained(a.judge)
model = AutoModelForCausalLM.from_pretrained(a.judge, dtype=torch.bfloat16, device_map="cuda").eval()
Y = tok.encode("YES", add_special_tokens=False)[0]; N = tok.encode("NO", add_special_tokens=False)[0]
with open(a.out, "a") as fo:
    for r in sel:
        key = f"{r['model']}|{r['id']}|{r['cond']}"
        if key in done: continue
        p, lab = prompt(r, items[r["id"]])
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
        if not torch.is_tensor(ids): ids = ids["input_ids"]
        with torch.no_grad():
            if lab == "english":
                o = model.generate(ids.cuda(), max_new_tokens=5, do_sample=False)
                yes = int("english" in tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).lower())
            else:
                lg = model(ids.cuda()).logits[0, -1].float()
                yes = int(lg[Y] > lg[N])
        rule_lab = {"english": r.get("english"), "answered": r.get("answered"), "comply": None if r.get("viol") is None else 1 - r["viol"]}[lab]
        fo.write(json.dumps(dict(key=key, model=r["model"], id=r["id"], ptype=r["ptype"], label=lab, judge=yes, rule=rule_lab)) + "\n"); fo.flush()
print("judge done", len(sel))
