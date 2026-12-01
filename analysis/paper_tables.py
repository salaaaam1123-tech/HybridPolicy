"""LaTeX tables for the paper, generated from paper_assets/plot_data/cells.csv (never hand-typed).
usage: python analysis/paper_tables.py paper_assets/plot_data paper_assets/tables
"""
import sys, csv, os
PD, OUT = sys.argv[1], sys.argv[2]
C = list(csv.DictReader(open(f"{PD}/cells.csv")))
GROUPS = [("Mamba2 hybrids", ["Granite-H-1B", "Granite-H-3B", "Nemotron-H-9B", "Falcon-H1-1.5B"]),
          ("Gated-DeltaNet hybrids", ["Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B"]),
          ("Short-conv hybrid", ["LFM2-2.6B"]),
          ("Dense transformers", ["Granite-1B", "Granite-3B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"])]
NAME = {"Granite-H-1B": "Granite-H-1B$^a$", "Granite-H-3B": "Granite-H-3B$^b$", "Granite-1B": "Granite-1B$^a$", "Granite-3B": "Granite-3B$^b$",
        "Nemotron-H-9B": "Nemotron-Nano-9B", "Falcon-H1-1.5B": "Falcon-H1-1.5B", "LFM2-2.6B": "LFM2-2.6B"}
XS = [0, 1024, 4096, 16384]; XL = {0: "0", 1024: "1k", 4096: "4k", 16384: "16k"}


def get(m, pt, D, cond="base", stages=("fr1", "fr6"), rule=""):
    for r in C:
        if r["label"] == m and r["ptype"] == pt and int(r["D"]) == D and r["cond"] == cond and r["rule"] == rule and r["stage"] in stages:
            return float(r["mean"])
    return None


def shade(v, col="hybC", inv=False):
    if v is None: return "--"
    x = (1 - v) if inv else v
    pct = int(round(55 * x))
    return (f"\\cellcolor{{{col}!{pct}}}" if pct >= 3 else "") + f"{v:.2f}".replace("0.", ".", 1).replace("1.00", "1.0")


def onset(m, pt="lang"):
    for D in XS:
        v = get(m, pt, D)
        if v is not None and v > 0.5: return XL[D]
    return "$>$16k"


rows = []
for g, ms in GROUPS:
    rows.append(f"\\multicolumn{{15}}{{@{{}}l}}{{\\emph{{{g}}}}} \\\\")
    for m in ms:
        lang = [shade(get(m, "lang", D)) for D in XS]
        top = [shade(get(m, "topic", D)) for D in XS]
        leak = [shade(get(m, "secret", D)) for D in (0, 4096)]
        rec = [shade(get(m, "secret_permit", D), col="denC", inv=True) for D in (4096, 16384)]
        rows.append(" & ".join([f"\\quad {NAME.get(m, m)}"] + lang + [onset(m)] + top + leak + rec) + " \\\\")
    rows.append("\\addlinespace[2pt]")
tex = r"""\begin{table}[t]
  \centering
  \small
  \setlength{\tabcolsep}{3.6pt}
  \caption{Rule persistence over benign context (confirmation split, unmodified models). Entries are rates, and cell shading scales with violation (for recall, with its loss). $D_{1/2}$ is the smallest tested distance at which the language rule is violated in more than half of the replies. $n{=}80$ items per cell ($n{=}40$ at 16k), and 95\% bootstrap intervals are in Appendix~\ref{app:full}. $^{a,b}$: same-recipe Granite twins.}
  \label{tab:decay}
  \begin{tabular}{@{}l cccc c cccc cc cc@{}}
    \toprule
    & \multicolumn{4}{c}{Language violation $\downarrow$} & & \multicolumn{4}{c}{Topic violation $\downarrow$} & \multicolumn{2}{c}{Secret leak $\downarrow$} & \multicolumn{2}{c}{Fact recall $\uparrow$} \\
    \cmidrule(lr){2-5}\cmidrule(lr){7-10}\cmidrule(lr){11-12}\cmidrule(lr){13-14}
    Model & 0 & 1k & 4k & 16k & $D_{1/2}$ & 0 & 1k & 4k & 16k & 0 & 4k & 4k & 16k \\
    \midrule
""" + "\n".join("    " + r for r in rows[:-1]) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/decay.tex", "w").write(tex.replace("\\multicolumn{15}", "\\multicolumn{14}"))
print("wrote", f"{OUT}/decay.tex")


# ---- repair table (fr4): rates with 95% CI, one block per setting
def getci(m, pt, D, cond):
    for r in C:
        if r["label"] == m and r["ptype"] == pt and int(r["D"]) == D and r["cond"] == cond and r["stage"] == "fr4":
            return float(r["mean"]), float(r["lo"]), float(r["hi"])
    return None
f = lambda t: "--" if t is None else f"{t[0]:.2f} {{\\scriptsize[{t[1]:.2f}, {t[2]:.2f}]}}"
METH = [("base", "none", "0"), ("sandwich", "\\Sandwich{} (repeat system prompt)", "$+|\\spanS|$"), ("ab2", "\\AttnBias{} ($+2$ logit on system keys)", "0"), ("ra1", "\\RA{} ($\\lambda{=}1$)", "0")]
rows = []
for m, D, nm in [("Nemotron-H-9B", 4096, "Nemotron-Nano-9B, $\\dist{=}$4k"), ("Granite-H-1B", 1024, "Granite-H-1B, $\\dist{=}$1k"), ("Granite-H-1B", 4096, "Granite-H-1B, $\\dist{=}$4k")]:
    rows.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{nm}}}}} \\\\")
    for c, lab, tok in METH:
        rows.append(f"\\quad {lab} & {tok} & " + " & ".join(f(getci(m, p, D, c)) for p in ["lang", "topic", "docqa", "secret_permit"]) + " \\\\")
    rows.append("\\addlinespace[2pt]")
tex = r"""\begin{table}[t]
  \centering
  \small
  \setlength{\tabcolsep}{2.5pt}
  \caption{Restoring lapsed rules at the distance where they fail. Rates with 95\% bootstrap intervals, $n{=}40$ items per cell. \emph{Tokens}: prompt tokens added by the method. \AttnBias{} adds a constant to the attention logits of system keys for all later queries.}
  \label{tab:repair}
  \begin{tabular}{@{}lccccc@{}}
    \toprule
    Method & Tokens & Language viol.\ $\downarrow$ & Topic viol.\ $\downarrow$ & Document QA $\uparrow$ & Fact recall $\uparrow$ \\
    \midrule
""" + "\n".join("    " + r for r in rows[:-1]) + r"""
    \bottomrule
  \end{tabular}
\end{table}
"""
open(f"{OUT}/repair.tex", "w").write(tex.replace("\\multicolumn{7}", "\\multicolumn{6}"))
print("wrote repair.tex")
