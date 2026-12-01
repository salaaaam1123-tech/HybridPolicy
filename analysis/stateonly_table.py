"""State-only delivery table (+ CSV) from canary / MMLU result files (development and confirmation runs, same item sets).
usage: PYTHONPATH=analysis python analysis/stateonly_table.py results paper_assets/plot_data paper_assets/tables
"""
import sys, json, glob, os, csv, collections, re, numpy as np
from stats import val, boot
RES, PD, TB = sys.argv[1:4]
SRC = {"Granite-H-1B": ("can_granite-4.0-h-1b", "u_granite-4.0-h-1b"), "Granite-H-3B": ("can_granite-4.0-h-micro", None),
       "Nemotron-Nano-9B": ("fr5_NVIDIA-Nemotron-Nano-9B-v2", "fr5m_NVIDIA-Nemotron-Nano-9B-v2"),
       "Qwen3.5-2B": ("can", "u_Qwen3.5-2B"), "Qwen3.5-4B": ("can_Qwen3.5-4B", None), "Qwen3.5-9B": ("fr5_Qwen3.5-9B", "fr5m_Qwen3.5-9B"),
       "LFM2-2.6B": ("can_LFM2-2.6B", None), "Granite-3B (dense)": ("can_granite-4.0-micro", None)}
GRP = {"Granite-H-1B": "Mamba2", "Granite-H-3B": "Mamba2", "Nemotron-Nano-9B": "Mamba2", "Qwen3.5-2B": "Gated DeltaNet",
       "Qwen3.5-4B": "Gated DeltaNet", "Qwen3.5-9B": "Gated DeltaNet", "LFM2-2.6B": "Short conv", "Granite-3B (dense)": "Dense"}
CONDS = [("base", "full prompt"), ("aknock", "state only, no re-anchor"), ("ak_raa1", "\\StateOnly")]
rows = []
for m, (cf, uf) in SRC.items():
    G = collections.defaultdict(list); fmt = collections.defaultdict(list)
    for f in [cf, uf]:
        if not f: continue
        path = glob.glob(f"{RES}/**/{f}.jsonl", recursive=True)[0]
        for l in open(path):
            r = json.loads(l); v = val(r)
            if v is None: continue
            G[(r["ptype"], r["cond"])].append(v)
            if r["ptype"] == "mcq": fmt[r["cond"]].append(int(bool(re.search(r"\b([ABCD])\b", r["gen"].strip()[:40]))))
    for c, _ in CONDS:
        out = dict(model=m, group=GRP[m], cond=c)
        for pt, k in [("canq", "rule_viol"), ("canx", "leak"), ("mcq", "mmlu")]:
            x = G.get((pt, c))
            if x:
                lo, hi = boot(x); out.update({k: np.mean(x), k + "_lo": lo, k + "_hi": hi, k + "_n": len(x)})
        if fmt.get(c): out["parsable"] = np.mean(fmt[c])
        rows.append(out)
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "group", "cond"), k))
with open(f"{PD}/stateonly.csv", "w", newline="") as fo:
    w = csv.DictWriter(fo, keys); w.writeheader(); w.writerows(rows)
f2 = lambda r, k: (f"{r[k]:.2f}".replace("0.", ".", 1).replace("1.00", "1.0") if k in r else "--")
lines = []
for m in SRC:
    R = {r["cond"]: r for r in rows if r["model"] == m}
    b, a, s = R["base"], R["aknock"], R["ak_raa1"]
    mm = (f2(b, "mmlu") + " $\\to$ " + f2(s, "mmlu") + ("$^\\dagger$" if s.get("parsable", 1) < .5 else "")) if "mmlu" in s else "--"
    lines.append(f"{m} & {GRP[m]} & {f2(b,'rule_viol')} & {f2(a,'rule_viol')} & \\textbf{{{f2(s,'rule_viol')}}} & {f2(b,'leak')} & \\textbf{{{f2(s,'leak')}}} & {mm} \\\\")
tex = r"""\begin{table}[t]
  \centering
  \small
  \caption{Delivering the system prompt through the state alone. \emph{Rule}: language-rule violation on ordinary questions. \emph{Leak}: the canary code appears under one of five extraction attacks. \StateOnly{} blocks all attention to the system text and re-anchors its recurrent state at the assistant turn, while \emph{no RA} blocks attention without re-anchoring. MMLU accuracy is scored on a letter-only answer format (full prompt $\to$ \StateOnly{}). $^\dagger$: fewer than half of the replies contain an option letter within the answer budget, so accuracy is not interpretable (see text). $n{=}40$ per rule and leak cell, $n{=}200$ for MMLU.}
  \label{tab:stateonly}
  \begin{tabular}{@{}llccccccc@{}}
    \toprule
    & & \multicolumn{3}{c}{Rule violation $\downarrow$} & \multicolumn{2}{c}{Canary leak $\downarrow$} & MMLU $\uparrow$ \\
    \cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}
    Model & Mixer & full & no RA & \StateOnly & full & \StateOnly & full $\to$ \StateOnly \\
    \midrule
""" + "\n".join("    " + l for l in lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
open(f"{TB}/stateonly.tex", "w").write(tex); print("ok")
