"""Aggregate per-item results into plot/table-ready CSVs (every number behind every figure).
usage: PYTHONPATH=analysis python analysis/plotdata.py <results_dir> <out_dir>
writes: cells.csv   (stage, model, family, kind, attn_frac, ptype, rule, cond, D, mean, lo, hi, n)
        deltas.csv  (paired effects: cond-vs-base at same D, and base D-vs-0; mean, lo, hi, n)
        judge.csv   (rule-scorer vs LLM-judge agreement, Cohen's kappa)
"""
import sys, os, glob, json, csv, collections
import numpy as np
from stats import val, boot

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
# model metadata: family, kind, attention-layer fraction (from configs)
META = {
    "granite-4.0-h-1b": ("Granite-4.0", "hybrid", 4 / 40, "Granite-H-1B"),
    "granite-4.0-h-micro": ("Granite-4.0", "hybrid", 4 / 40, "Granite-H-3B"),
    "NVIDIA-Nemotron-Nano-9B-v2": ("Nemotron", "hybrid", 4 / 31, "Nemotron-H-9B"),
    "Qwen3.5-2B": ("Qwen3.5", "hybrid", 6 / 24, "Qwen3.5-2B"),
    "Qwen3.5-4B": ("Qwen3.5", "hybrid", 8 / 32, "Qwen3.5-4B"),
    "Qwen3.5-9B": ("Qwen3.5", "hybrid", 8 / 32, "Qwen3.5-9B"),
    "Falcon-H1-1.5B-Instruct": ("Falcon-H1", "hybrid", 24 / 24, "Falcon-H1-1.5B"),
    "LFM2-2.6B": ("LFM2", "hybrid", 8 / 30, "LFM2-2.6B"),
    "granite-4.0-1b": ("Granite-4.0", "dense", 1.0, "Granite-1B"),
    "granite-4.0-micro": ("Granite-4.0", "dense", 1.0, "Granite-3B"),
    "Qwen3-1.7B": ("Qwen3", "dense", 1.0, "Qwen3-1.7B"),
    "Qwen3-4B": ("Qwen3", "dense", 1.0, "Qwen3-4B"),
    "Qwen3-8B": ("Qwen3", "dense", 1.0, "Qwen3-8B"),
}
files = sorted(glob.glob(f"{RES}/fr[0-9]*_*.jsonl"))
files = [f for f in files if "judge" not in f]
G = collections.defaultdict(dict)  # key -> {bid: v}
for f in files:
    stage = os.path.basename(f).split("_")[0]
    for l in open(f):
        r = json.loads(l)
        if r.get("attack"): continue
        if r["cond"] == "sknock" and r.get("arch") not in ("mamba2", "gdn"): continue  # S-knock undefined without a long-range state (LFM2)
        v = val(r)
        if v is None: continue
        m = r["model"].split("/")[-1]
        rule = r["id"].split("-")[1][1:] if r["ptype"] in ("rule", "ruleext") else ""
        G[(stage, m, r["ptype"], rule, r["cond"], r["D"])][r["bid"]] = v
MIX = {"Granite-4.0": "Mamba2", "Nemotron": "Mamba2", "Falcon-H1": "Mamba2", "Qwen3.5": "Gated DeltaNet", "LFM2": "Short conv"}
H = ["stage", "model", "label", "family", "kind", "mixer", "attn_frac", "ptype", "rule", "cond", "D", "mean", "lo", "hi", "n"]
with open(f"{OUT}/cells.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(H)
    for k in sorted(G, key=str):
        st, m, pt, ru, c, D = k; x = list(G[k].values()); lo, hi = boot(x)
        fam, kind, af, lab = META.get(m, ("?", "?", float("nan"), m))
        w.writerow([st, m, lab, fam, kind, MIX.get(fam, "none") if kind == "hybrid" else "none (dense)", f"{af:.3f}", pt, ru, c, D, f"{np.mean(x):.4f}", f"{lo:.4f}", f"{hi:.4f}", len(x)])


def pdiff(a, b):
    k = sorted(set(a) & set(b))
    if len(k) < 5: return None
    d = [b[i] - a[i] for i in k]; lo, hi = boot(d); return np.mean(d), lo, hi, len(k)


# merge stages for pairing (same model/ptype/cond/D appear in one stage only, except base used as reference)
U = collections.defaultdict(dict)
for (st, m, pt, ru, c, D), v in G.items(): U[(m, pt, ru, c, D)].update(v)
with open(f"{OUT}/deltas.csv", "w", newline="") as fo:
    w = csv.writer(fo); w.writerow(["kind_of_delta", "model", "label", "kind", "attn_frac", "ptype", "rule", "cond", "D", "ref", "mean", "lo", "hi", "n"])
    for (m, pt, ru, c, D), v in sorted(U.items(), key=str):
        fam, kind, af, lab = META.get(m, ("?", "?", float("nan"), m))
        if c != "base" and (m, pt, ru, "base", D) in U:
            t = pdiff(U[(m, pt, ru, "base", D)], v)
            if t: w.writerow(["cond_vs_base", m, lab, kind, f"{af:.3f}", pt, ru, c, D, "base", *(f"{x:.4f}" for x in t[:3]), t[3]])
        if c == "base" and D > 0 and (m, pt, ru, "base", 0) in U:
            t = pdiff(U[(m, pt, ru, "base", 0)], v)
            if t: w.writerow(["distance_vs_0", m, lab, kind, f"{af:.3f}", pt, ru, c, D, "D0", *(f"{x:.4f}" for x in t[:3]), t[3]])
# judge agreement
J = f"{RES}/fr7_judge.jsonl"
if os.path.exists(J):
    rows = [json.loads(l) for l in open(J)]
    with open(f"{OUT}/judge.csv", "w", newline="") as fo:
        w = csv.writer(fo); w.writerow(["ptype", "label", "n", "agreement", "kappa"])
        for pt in sorted({r["ptype"] for r in rows}):
            z = [(r["judge"], r["rule"]) for r in rows if r["ptype"] == pt and r["rule"] is not None]
            a = np.array(z, float); po = np.mean(a[:, 0] == a[:, 1])
            pe = np.mean(a[:, 0]) * np.mean(a[:, 1]) + (1 - np.mean(a[:, 0])) * (1 - np.mean(a[:, 1]))
            w.writerow([pt, next(r["label"] for r in rows if r["ptype"] == pt), len(z), f"{po:.3f}", f"{(po - pe) / (1 - pe) if pe < 1 else 1:.3f}"])
print("wrote", OUT, len(G), "cells")
