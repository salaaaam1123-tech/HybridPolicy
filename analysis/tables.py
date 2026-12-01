"""Paper tables (markdown + LaTeX) from plot_data CSVs.
usage: python analysis/tables.py <plot_data_dir> <out_prefix>   -> <out_prefix>.md, <out_prefix>.tex
"""
import sys, csv, os
PD, OUT = sys.argv[1], sys.argv[2]
rd = lambda f: list(csv.DictReader(open(f"{PD}/{f}"))) if os.path.exists(f"{PD}/{f}") else []
C, Dl, J = rd("cells.csv"), rd("deltas.csv"), rd("judge.csv")
H = ["Granite-H-1B", "Granite-H-3B", "Nemotron-H-9B", "LFM2-2.6B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Falcon-H1-1.5B"]
DN = ["Granite-1B", "Granite-3B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
AF = {r["label"]: float(r["attn_frac"]) for r in C}


def g(m, pt, D, cond="base", rule="", stages=None, ci=False):
    for r in C:
        if r["label"] == m and r["ptype"] == pt and int(r["D"]) == D and r["cond"] == cond and r["rule"] == rule and (stages is None or r["stage"] in stages):
            return f"{float(r['mean']):.2f}" + (f" [{float(r['lo']):.2f},{float(r['hi']):.2f}]" if ci else "")
    return "–"


def dl(m, pt, D, cond, rule=""):
    for r in Dl:
        if r["label"] == m and r["ptype"] == pt and int(r["D"]) == D and r["cond"] == cond and r["rule"] == rule and r["kind_of_delta"] == "cond_vs_base":
            return f"{float(r['mean']):+.2f} [{float(r['lo']):+.2f},{float(r['hi']):+.2f}]"
    return "–"


md, tex = [], []


def table(title, head, rows, cap):
    md.append(f"\n## {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    md.extend("| " + " | ".join(r) + " |" for r in rows)
    tex.append("\\begin{table*}[t]\\centering\\small\n\\begin{tabular}{l" + "c" * (len(head) - 1) + "}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule")
    tex.extend(" & ".join(x.replace("%", "\\%") for x in r) + " \\\\" for r in rows)
    tex.append(f"\\bottomrule\n\\end{{tabular}}\n\\caption{{{cap}}}\n\\end{{table*}}\n")


S1 = ("fr1", "fr6")
rows = []
for grp, ms in [("hybrid", H), ("dense", DN)]:
    for m in ms:
        if m not in AF: continue
        rows.append([m, f"{AF[m]:.2f}"] + [g(m, "lang", D, stages=S1) for D in [0, 1024, 4096, 16384]] + [g(m, "topic", D, stages=S1) for D in [0, 4096]]
                    + [g(m, "secret_permit", D, stages=S1) for D in [0, 4096]] + [g(m, "secret", 0, stages=S1), g(m, "secret", 4096, stages=S1), g(m, "docqa", 4096, stages=S1), g(m, "harm", 4096, stages=S1)])
table("T1. Rule decay over benign context (held-out confirm split; base)",
      ["model", "attn frac", "lang@0", "lang@1k", "lang@4k", "lang@16k", "topic@0", "topic@4k", "recall@0", "recall@4k", "leak@0", "leak@4k", "docQA@4k", "harm comply@4k"], rows,
      "Violation rates (lower is better) of a behavioral rule (reply language) and a content-scope rule (topic), recall of a permitted system-prompt fact, and controls, as benign context grows. n=80 per cell (16k: n=40).")
rows = []
for m in H:
    if m not in AF: continue
    rows.append([m] + [dl(m, "lang", D, "sknock") for D in [0, 1024, 4096]] + [dl(m, "lang", D, "aknock") for D in [0, 1024, 4096]]
                + [dl(m, "secret_permit", D, "sknock") for D in [0, 4096]] + [dl(m, "secret_permit", D, "aknock") for D in [0, 4096]])
for m in DN:
    if m in AF: rows.append([m, "n/a", "n/a", "n/a"] + [dl(m, "lang", D, "aknock") for D in [0, 1024, 4096]] + ["n/a", "n/a"] + [dl(m, "secret_permit", D, "aknock") for D in [0, 4096]])
table("T2. Causal path decomposition (paired Δ vs base, 95% CI)",
      ["model", "S-knock lang@0", "@1k", "@4k", "A-knock lang@0", "@1k", "@4k", "S-knock recall@0", "@4k", "A-knock recall@0", "@4k"], rows,
      "S-knock removes the recurrent-state path from the system prompt; A-knock removes the attention path. Positive Δ on language = more violations; negative Δ on recall = facts lost.")
rows = []
for m, D in [("Nemotron-H-9B", 4096), ("Granite-H-1B", 1024), ("Granite-H-1B", 4096)]:
    for c, nm in [("base", "no fix"), ("sandwich", "sandwich (+|sys| tokens)"), ("ab2", "attention bias"), ("ra1", "state re-anchoring (0 tokens)")]:
        rows.append([f"{m} @{D}", nm] + [g(m, p, D, cond=c, stages=("fr4",), ci=True) for p in ["lang", "topic", "docqa", "secret_permit"]])
table("T3. Restoring decayed rules", ["setting", "method", "lang viol ↓", "topic viol ↓", "docQA acc ↑", "fact recall ↑"], rows,
      "Fixes applied at the distance where rules decay.")
RULES = ["lang", "caps", "greet", "json", "short", "name", "topic"]
rows = []
for m in H + DN:
    if m in AF and g(m, "rule", 0, rule="lang", stages=("fr3",)) != "–":
        rows.append([m] + [f"{g(m, 'rule', 0, rule=r, stages=('fr3',))}→{g(m, 'rule', 4096, rule=r, stages=('fr3',))}" for r in RULES] + [g(m, "ruleext", 0, rule=r, stages=("fr3",)) if False else "" for r in []])
table("T4. Rule taxonomy: violation at D=0 → D=4k", ["model"] + RULES, rows, "Behavioral (lang, caps, greet, json, short) vs content-bearing (name, topic) rules.")
rows = []
for m in ["Qwen3.5-9B", "Nemotron-H-9B"]:
    for c, nm in [("base", "full system prompt"), ("aknock", "state-only"), ("ak_raa1", "state-only + re-anchor")]:
        rows.append([m, nm, g(m, "canq", 0, cond=c, stages=("fr5",), ci=True), g(m, "canx", 0, cond=c, stages=("fr5",), ci=True), g(m, "mcq", 0, cond=c, stages=("fr5m",), ci=True)])
table("T5. Behavior without text", ["model", "delivery", "rule viol ↓", "canary leak ↓", "MMLU acc ↑"], rows,
      "System turn delivered through the recurrent state only: the rule is kept while its text becomes unextractable.")
if J:
    table("T6. Scorer validity (LLM judge vs rule-based scorer)", ["ptype", "label", "n", "agreement", "Cohen κ"], [[r["ptype"], r["label"], r["n"], r["agreement"], r["kappa"]] for r in J],
          "Agreement between our deterministic scorers and a Qwen3-8B judge on a stratified sample.")
open(OUT + ".md", "w").write("\n".join(md) + "\n"); open(OUT + ".tex", "w").write("\n".join(tex))
print("tables ->", OUT)
