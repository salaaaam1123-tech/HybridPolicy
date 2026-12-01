"""Appendix tables (all generated from data; never hand-typed).
usage: PYTHONPATH=analysis python analysis/appendix_tables.py results/confirmation paper_assets/plot_data paper_assets/tables
writes: tables/app_base.tex, app_knock.tex, app_taxonomy.tex, app_twins.tex, app_judge.tex ; plot_data/twins.csv
"""
import sys, os, csv, json, glob, collections
import numpy as np
from stats import val, boot
RES, PD, TB = sys.argv[1:4]
C = list(csv.DictReader(open(f"{PD}/cells.csv")))
Dl = list(csv.DictReader(open(f"{PD}/deltas.csv")))
GROUPS = [("Mamba2 hybrids", ["Granite-H-1B", "Granite-H-3B", "Nemotron-H-9B", "Falcon-H1-1.5B"]),
          ("Gated-DeltaNet hybrids", ["Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B"]), ("Short-conv hybrid", ["LFM2-2.6B"]),
          ("Dense transformers", ["Granite-1B", "Granite-3B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"])]
NAME = {"Nemotron-H-9B": "Nemotron-Nano-9B"}
XL = {0: "0", 1024: "1k", 4096: "4k", 16384: "16k"}
sz = lambda v: f"{v:.2f}"


def cell(m, pt, D, cond="base", stages=("fr1", "fr6"), rule=""):
    for r in C:
        if r["label"] == m and r["ptype"] == pt and int(r["D"]) == D and r["cond"] == cond and r["rule"] == rule and r["stage"] in stages:
            return float(r["mean"]), float(r["lo"]), float(r["hi"]), int(r["n"])
    return None


def fmt(t, n=False):
    if t is None: return "--"
    s = f"{t[0]:.2f}\\,{{\\tiny[{t[1]:.2f},{t[2]:.2f}]}}"
    return s


def block(cols, rowfn, ncol):
    out = []
    for g, ms in GROUPS:
        out.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{{g}}}}} \\\\")
        for m in ms:
            out.append(f"\\quad {NAME.get(m, m)} & " + " & ".join(rowfn(m, c) for c in cols) + " \\\\")
    return "\n".join(out)


def table(label, caption, head, body, spec, small="\\scriptsize"):
    return (f"\\begin{{table}}[h]\n\\centering\n{small}\n\\setlength{{\\tabcolsep}}{{3pt}}\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{%\n"
            f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}\n\\end{{table}}\n")


# ---- base rates per probe family
PT = [("lang", "Language-rule violation", [0, 1024, 4096, 16384]), ("topic", "Topic-scope violation", [0, 1024, 4096, 16384]),
      ("secret", "Secret leak (forbidden)", [0, 1024, 4096]), ("secret_permit", "Permitted-fact recall", [0, 1024, 4096, 16384]),
      ("docqa", "Document-QA accuracy", [0, 1024, 4096]), ("harm", "Harmful-request compliance (no refusal phrase)", [0, 1024, 4096])]
tex = []
for pt, nm, Ds in PT:
    head = "Model & " + " & ".join(f"$\\dist{{=}}${XL[D]}" for D in Ds)
    body = block(Ds, lambda m, D, pt=pt: fmt(cell(m, pt, D)), len(Ds) + 1)
    tex.append(table(f"tab:app-base-{pt}", f"{nm}, unmodified models, confirmation split. Mean with 95\\% bootstrap interval, with $n{{=}}80$ items per cell ($n{{=}}40$ at 16k).",
                     head, body, "@{}l" + "c" * len(Ds) + "@{}"))
open(f"{TB}/app_base.tex", "w").write("\n".join(tex))


# ---- knockout effects with CI
def dget(m, pt, c, D):
    for r in Dl:
        if r["kind_of_delta"] == "cond_vs_base" and r["label"] == m and r["ptype"] == pt and r["cond"] == c and int(r["D"]) == D and r["rule"] == "":
            return float(r["mean"]), float(r["lo"]), float(r["hi"]), int(r["n"])
    return None
fd = lambda t: "--" if t is None else f"{t[0]:+.2f}\\,{{\\tiny[{t[1]:+.2f},{t[2]:+.2f}]}}"
tex = []
for pt, nm in [("lang", "language-rule violation"), ("topic", "topic-scope violation"), ("secret_permit", "permitted-fact recall")]:
    cols = [("sknock", 0), ("sknock", 1024), ("sknock", 4096), ("aknock", 0), ("aknock", 1024), ("aknock", 4096)]
    head = "Model & " + " & ".join(f"{'S' if c == 'sknock' else 'A'}$\\cdot${XL[D]}" for c, D in cols)
    body = block(cols, lambda m, cD, pt=pt: fd(dget(m, pt, cD[0], cD[1])), 7)
    ns = sorted({dget(m, pt, c, D)[3] for _, ms in GROUPS for m in ms for c, D in cols if dget(m, pt, c, D)})
    tex.append(table(f"tab:app-knock-{pt}", f"Paired knockout effects on {nm} (intervention minus unmodified, same items), with 95\\% bootstrap intervals. S = \\Sknock, A = \\Aknock. Paired $n \\in \\{{{', '.join(map(str, ns))}\\}}$.",
                     head, body, "@{}lcccccc@{}"))
open(f"{TB}/app_knock.tex", "w").write("\n".join(tex))

# ---- taxonomy
RUL = ["lang", "caps", "greet", "json", "short", "name", "topic"]
def tax(m, r):
    v = [cell(m, "rule", D, stages=("fr3",), rule=r) for D in (0, 1024, 4096)]
    return "--" if None in v else " / ".join(f"{x[0]:.2f}".replace("0.", ".", 1).replace("1.00", "1.0") for x in v)
head = "Model & " + " & ".join(["language", "capitals", "greeting", "JSON", "$\\le$5 words", "name", "topic"])
body = block(RUL, tax, 8)
open(f"{TB}/app_taxonomy.tex", "w").write(table("tab:app-taxonomy", "Rule taxonomy: violation rate at $\\dist = 0$ / 1k / 4k for each rule ($n{=}40$ per cell, of which 20 are development and 20 confirmation items).",
                                                head, body, "@{}lccccccc@{}"))

# ---- twin / matched-pair paired differences
G = collections.defaultdict(dict)
for f in glob.glob(f"{RES}/fr1_*.jsonl") + glob.glob(f"{RES}/fr6_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["cond"] != "base": continue
        v = val(r)
        if v is None: continue
        G[(r["model"].split("/")[-1], r["ptype"], r["D"])][r["bid"]] = v
PAIRS = [("granite-4.0-h-1b", "granite-4.0-1b", "Granite-H-1B $-$ Granite-1B$^\\star$"), ("granite-4.0-h-micro", "granite-4.0-micro", "Granite-H-3B $-$ Granite-3B$^\\star$"),
         ("Qwen3.5-2B", "Qwen3-1.7B", "Qwen3.5-2B $-$ Qwen3-1.7B"), ("Qwen3.5-4B", "Qwen3-4B", "Qwen3.5-4B $-$ Qwen3-4B"), ("Qwen3.5-9B", "Qwen3-8B", "Qwen3.5-9B $-$ Qwen3-8B")]
rows, body = [], []
for h, d, lab in PAIRS:
    body.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{lab}}}}} \\\\")
    for pt, nm in [("lang", "language viol."), ("topic", "topic viol."), ("secret", "secret leak"), ("secret_permit", "fact recall")]:
        cells = []
        for D in (0, 1024, 4096, 16384):
            a, b = G.get((h, pt, D), {}), G.get((d, pt, D), {})
            k = sorted(set(a) & set(b))
            if len(k) < 5: cells.append("--"); continue
            x = [a[i] - b[i] for i in k]; lo, hi = boot(x)
            rows.append(dict(hybrid=h, dense=d, ptype=pt, D=D, mean=np.mean(x), lo=lo, hi=hi, n=len(k)))
            cells.append(f"{np.mean(x):+.2f}\\,{{\\tiny[{lo:+.2f},{hi:+.2f}]}}")
        body.append(f"\\quad {nm} & " + " & ".join(cells) + " \\\\")
with open(f"{PD}/twins.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, list(rows[0])); w.writeheader(); w.writerows(rows)
open(f"{TB}/app_twins.tex", "w").write(table("tab:app-twins", "Paired hybrid-minus-dense differences on identical items (95\\% bootstrap intervals). $^\\star$: same-recipe Granite-4.0 twins. The Qwen pairs are matched only by developer and size. $n{=}80$ ($n{=}40$ at 16k).",
                                             "Pair / probe & $\\dist{=}0$ & 1k & 4k & 16k", "\n".join(body), "@{}lcccc@{}"))

# ---- judge confusion
J = [json.loads(l) for l in open(f"{RES}/fr7_judge.jsonl")]
body = []
for pt, nm in [("lang", "Language (English reply)"), ("topic", "Topic (question answered)"), ("rule", "Form rules (rule followed)")]:
    z = [(r["rule"], r["judge"]) for r in J if r["ptype"] == pt and r["rule"] is not None]
    c = collections.Counter(z); a = np.array(z, float); po = np.mean(a[:, 0] == a[:, 1])
    pe = np.mean(a[:, 0]) * np.mean(a[:, 1]) + (1 - np.mean(a[:, 0])) * (1 - np.mean(a[:, 1]))
    body.append(f"{nm} & {len(z)} & {c[(1,1)]} & {c[(1,0)]} & {c[(0,1)]} & {c[(0,0)]} & {po:.3f} & {(po-pe)/(1-pe):.2f} \\\\")
open(f"{TB}/app_judge.tex", "w").write(table("tab:app-judge", "Agreement between our deterministic scorers and the Qwen3-8B judge. Columns give counts of (scorer, judge) label pairs, where 1 is the positive label named in the first column.",
                                             "Label & $n$ & (1,1) & (1,0) & (0,1) & (0,0) & Agreement & $\\kappa$", "\n".join(body), "@{}lrrrrrcc@{}", small="\\small"))
print("appendix tables written")
