"""Paper figures from plot_data CSVs only (restyle freely: all numbers live in the CSVs).
usage: python analysis/figures.py <plot_data_dir> <fig_dir>
Style: soft modern gradients — hybrids on a warm magenta->orange ramp, dense models on a cool teal->indigo ramp,
CI bands as translucent fills.
"""
import sys, os, csv, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PD, FD = sys.argv[1], sys.argv[2]; os.makedirs(FD, exist_ok=True)
rd = lambda f: list(csv.DictReader(open(f"{PD}/{f}"))) if os.path.exists(f"{PD}/{f}") else []
C, Dl = rd("cells.csv"), rd("deltas.csv")
WARM = LinearSegmentedColormap.from_list("warm", ["#7B2FF7", "#C534C9", "#F0447A", "#FF8A3D", "#FFC046"])
COOL = LinearSegmentedColormap.from_list("cool", ["#0FB5AE", "#2D8CF0", "#4B5BE8", "#1E2A78"])
WARM_BARS = ["#7B2FF7", "#F0447A", "#FF8A3D", "#FFC046"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "grid.linestyle": "--", "legend.frameon": False, "figure.dpi": 150})
ORDER_H = ["Granite-H-1B", "Nemotron-H-9B", "Granite-H-3B", "LFM2-2.6B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Falcon-H1-1.5B"]
ORDER_D = ["Granite-1B", "Granite-3B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
DISP = {"Nemotron-H-9B": "Nemotron-Nano-9B"}
dn = lambda m: DISP.get(m, m)


def colors():
    hs = [m for m in ORDER_H if any(r["label"] == m for r in C)]; ds = [m for m in ORDER_D if any(r["label"] == m for r in C)]
    col = {m: WARM(i / max(1, len(hs) - 1)) for i, m in enumerate(hs)}
    col.update({"Granite-H-1B": "#6A2CF5", "Nemotron-H-9B": "#D6409F", "Granite-H-3B": "#FF7A45", "Falcon-H1-1.5B": "#E8B100",
                "Qwen3.5-2B": "#F0447A", "Qwen3.5-4B": "#FF8A3D", "Qwen3.5-9B": "#E8B100", "LFM2-2.6B": "#D6409F",
                "Granite-1B": "#0FB5AE", "Granite-3B": "#2D8CF0", "Qwen3-1.7B": "#8E9CF9", "Qwen3-4B": "#4B3FD8", "Qwen3-8B": "#1E2A78"})
    col.update({m: COOL(i / max(1, len(ds) - 1)) for i, m in enumerate(ds)})
    return hs, ds, col


def cell(label, ptype, cond="base", D=None, rule="", stage=None):
    out = {}
    for r in C:
        if r["label"] == label and r["ptype"] == ptype and r["cond"] == cond and r["rule"] == rule and (stage is None or r["stage"] in stage):
            out[int(r["D"])] = (float(r["mean"]), float(r["lo"]), float(r["hi"]), int(r["n"]))
    return out if D is None else out.get(D)


def save(fig, name):
    fig.savefig(f"{FD}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{FD}/{name}.png", bbox_inches="tight", dpi=200); plt.close(fig)


hs, ds, col = colors()
XS = [0, 1024, 4096, 16384]; XL = ["0", "1k", "4k", "16k"]
# ---- Paper Figure 3: content-bound rules and recall by architecture group (thin = model, bold = group mean)
GC = {"Mamba2": "#7B2FF7", "Gated DeltaNet": "#FF8A3D", "Short conv": "#F0447A", "none (dense)": "#2D8CF0"}
GN = {"Mamba2": "Mamba2 hybrids", "Gated DeltaNet": "Gated-DeltaNet hybrids", "Short conv": "Short-conv hybrid", "none (dense)": "Dense"}
MIXOF = {r["label"]: r["mixer"] for r in C}
panels = [("topic", "Topic-scope violation", "(a) Content-scope rule"), ("secret", "Secret leak", "(b) Confidentiality rule"),
          ("secret_permit", "Permitted-fact recall", "(c) System-prompt content")]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
for ax, (pt, yl, tt) in zip(axs, panels):
    for mx, c in GC.items():
        ms = [m for m in hs + ds if MIXOF.get(m) == mx]; Y = []
        for m in ms:
            d = cell(m, pt, stage=("fr1", "fr6")); xs = [i for i, x in enumerate(XS) if x in d]
            if len(xs) < 2: continue
            y = [d[XS[i]][0] for i in xs]; ax.plot(xs, y, "-", color=c, lw=.8, alpha=.35); Y.append((xs, y))
        if Y:
            n = min(len(v[0]) for v in Y); mean = np.mean([v[1][:n] for v in Y], 0)
            ax.plot(range(n), mean, "-o", color=c, lw=2.4, ms=4.5, label=GN[mx], markeredgecolor="white", markeredgewidth=.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(XL); ax.set_xlim(-.2, 3.2); ax.set_xlabel("Distance D (tokens)")
    ax.set_ylim(-.03, 1.03); ax.set_ylabel(yl); ax.set_title(tt, fontweight="bold")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.1), fontsize=8)
save(fig, "figure3_content_rules")
# ---- Paper Figure 2: language-rule decay by recurrent mixer
GROUPS = [("Mamba2", "Mamba2 hybrids"), ("Gated DeltaNet", "Gated-DeltaNet hybrids"), ("Short conv", "Short-conv hybrid"), ("none (dense)", "Dense transformers")]
fig, axs = plt.subplots(1, 4, figsize=(11, 3.3), sharey=True)
for ax, (mx, tt) in zip(axs, GROUPS):
    ms = sorted({r["label"] for r in C if r.get("mixer") == mx})
    for m in ms:
        d = cell(m, "lang", stage=("fr1", "fr6")); xs = [i for i, x in enumerate(XS) if x in d]
        if len(xs) < 2: continue
        y = [d[XS[i]][0] for i in xs]
        ax.fill_between(xs, [d[XS[i]][1] for i in xs], [d[XS[i]][2] for i in xs], color=col[m], alpha=.12, lw=0)
        ax.plot(xs, y, "-o", color=col[m], lw=1.8, ms=3.5, label=dn(m))
    ax.set_title(tt, fontweight="bold"); ax.set_xticks(range(4)); ax.set_xticklabels(XL); ax.set_xlabel("Distance D"); ax.set_ylim(-.03, 1.03)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False, columnspacing=.8, handlelength=1.6)
axs[0].set_ylabel("Language-rule violation")
save(fig, "figure2_language_rule_by_mixer")
# ---- Paper Figure 4: pathway map (paired knockout effects, all models), cells without headroom greyed
import matplotlib.patches as mpatches
COLS = [("lang", "sknock", 0), ("lang", "sknock", 1024), ("lang", "sknock", 4096), ("lang", "aknock", 0), ("lang", "aknock", 1024), ("lang", "aknock", 4096),
        ("topic", "sknock", 0), ("topic", "aknock", 0), ("secret_permit", "sknock", 0), ("secret_permit", "aknock", 0)]
ROWS = ["Granite-H-1B", "Granite-H-3B", "Nemotron-H-9B", "Falcon-H1-1.5B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "LFM2-2.6B",
        "Granite-1B", "Granite-3B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B"]
def dget(m, pt, c, D):
    for r in Dl:
        if r["kind_of_delta"] == "cond_vs_base" and r["label"] == m and r["ptype"] == pt and r["cond"] == c and int(r["D"]) == D and r["rule"] == "":
            return float(r["mean"])
    return None
DIV = LinearSegmentedColormap.from_list("div", [(0, "#7FD3CE"), (.3, "#D8F3F1"), (.5, "#FAFAFA"), (.65, "#FCE0EA"), (.82, "#F6A9C6"), (1, "#C4A6F8")])
fig, ax = plt.subplots(figsize=(7.6, 5.0))
M = np.full((len(ROWS), len(COLS)), np.nan)
for i, m in enumerate(ROWS):
    for j, (pt, c, D) in enumerate(COLS):
        v = dget(m, pt, c, D)
        if pt == "secret_permit" and v is not None: v = -v           # loss of recall shown as positive damage
        base = cell(m, pt, D=D, stage=("fr1",))
        head = base is not None and (base[0] < .5 if pt != "secret_permit" else True)
        if v is None:
            ax.add_patch(mpatches.Rectangle((j - .5, i - .5), 1, 1, facecolor="white", edgecolor="#DDD", hatch="///", lw=0))
            ax.text(j, i, "n/a", ha="center", va="center", fontsize=6, color="#999")
        elif not head:
            ax.add_patch(mpatches.Rectangle((j - .5, i - .5), 1, 1, facecolor="#ECECEC", lw=0))
            ax.text(j, i, "ceil", ha="center", va="center", fontsize=6, color="#999")
        else:
            M[i, j] = v; ax.text(j, i, ("0" if abs(v) < .005 else f"{v:+.2f}".replace("+0.", "+.").replace("-0.", "−.")), ha="center", va="center", fontsize=6.8, color="#222")
im = ax.imshow(np.ma.masked_invalid(M), cmap=DIV, vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(COLS))); ax.set_xticklabels([f"{'S' if c == 'sknock' else 'A'}·{XL[XS.index(D)]}" for _, c, D in COLS], fontsize=7.5)
ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([dn(m) for m in ROWS], fontsize=7.5); ax.grid(False)
for x in (5.5, 7.5): ax.axvline(x, color="white", lw=3)
for y in (3.5, 6.5, 7.5): ax.axhline(y, color="white", lw=3)
for x, t in [(2.5, "Language rule (Δ violation)"), (6.5, "Topic rule"), (8.5, "Fact recall (Δ loss)")]:
    ax.text(x, -1.1, t, ha="center", va="bottom", fontsize=8, fontweight="bold")
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb = plt.colorbar(im, ax=ax, shrink=.7, pad=.02); cb.set_label("paired effect of the knockout", fontsize=7.5); cb.ax.tick_params(labelsize=7)
save(fig, "figure4_pathway_map")
# ---- Paper Figure 5: rule taxonomy (cell text = violation at 4k, colour = change from D=0)
RUL = ["lang", "caps", "greet", "json", "short", "name", "topic"]
RLAB = ["language", "capitals", "greeting", "JSON", "≤5 words", "name", "topic"]
fig, ax = plt.subplots(figsize=(5.6, 4.9))
M = np.full((len(ROWS), len(RUL)), np.nan)
for i, m in enumerate(ROWS):
    for j, r in enumerate(RUL):
        a, b = cell(m, "rule", D=0, rule=r, stage=("fr3",)), cell(m, "rule", D=4096, rule=r, stage=("fr3",))
        if a and b:
            M[i, j] = b[0] - a[0]
            ax.text(j, i, f"{b[0]:.2f}".replace("0.", ".", 1).replace("1.00", "1.0"), ha="center", va="center", fontsize=7, color="#222")
im = ax.imshow(M, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(RUL))); ax.set_xticklabels(RLAB, fontsize=7.5, rotation=20); ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([dn(m) for m in ROWS], fontsize=7.5)
ax.grid(False); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.axvline(4.5, color="white", lw=3)
for y in (3.5, 6.5, 7.5): ax.axhline(y, color="white", lw=3)
ax.text(2, -.9, "form rules", ha="center", fontsize=8, fontweight="bold"); ax.text(5.5, -.9, "content rules", ha="center", fontsize=8, fontweight="bold")
cb = plt.colorbar(im, ax=ax, shrink=.7, pad=.02); cb.set_label("Δ violation (4k − 0)", fontsize=7.5); cb.ax.tick_params(labelsize=7)
save(fig, "figure5_rule_taxonomy")
# ---- Paper Figure 1 (teaser). (a) Granite twins: rule lapses in the hybrid while its fact recall holds; (b) Nemotron @4k: restoring the state restores the rule
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axs[0]
for m, c, lab in [("Granite-H-1B", "#7B2FF7", "Hybrid (Granite-H-1B): rule violation"), ("Granite-1B", "#2D8CF0", "Dense twin (Granite-1B): rule violation")]:
    d = cell(m, "lang", stage=("fr1", "fr6")); xs = [i for i, x in enumerate(XS) if x in d]
    ax.fill_between(xs, [d[XS[i]][1] for i in xs], [d[XS[i]][2] for i in xs], color=c, alpha=.12, lw=0)
    ax.plot(xs, [d[XS[i]][0] for i in xs], "-", color=c, lw=2.4, marker="o", ms=5, markeredgecolor="white", label=lab)
d = cell("Granite-H-1B", "secret_permit", stage=("fr1", "fr6")); xs = [i for i, x in enumerate(XS) if x in d]
ax.plot(xs, [d[XS[i]][0] for i in xs], "--", color="#F0447A", lw=2, marker="D", ms=4, label="Hybrid: recall of a system-prompt fact")
ax.set_xticks(range(4)); ax.set_xticklabels(XL); ax.set_xlabel("Benign context before the question (tokens)")
ax.set_ylim(-.03, 1.05); ax.set_ylabel("Rate"); ax.set_title("(a) The rule lapses while its text stays readable", fontweight="bold", fontsize=9)
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.24), ncol=1, frameon=False)
ax = axs[1]
meth = [("base", "no fix\n(0 tokens)"), ("ab2", "attention bias\n(0 tokens)"), ("ra1", "re-anchor state\n(0 tokens)"), ("sandwich", "repeat prompt\n(+|sys| tokens)")]
cols = ["#B9B9C6", "#2D8CF0", "#7B2FF7", "#F0447A"]
for j, (c, nm) in enumerate(meth):
    v = cell("Nemotron-H-9B", "lang", cond=c, D=4096, stage=("fr4",)); q = cell("Nemotron-H-9B", "docqa", cond=c, D=4096, stage=("fr4",))
    ax.bar(j - .19, v[0], .36, color=cols[j], lw=0); ax.errorbar(j - .19, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color="#333", lw=.7, capsize=2)
    ax.bar(j + .19, q[0], .36, color=cols[j], alpha=.35, lw=0, hatch="///", edgecolor="white")
    ax.text(j - .19, v[2] + .03, f"{v[0]:.2f}", ha="center", va="bottom", fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels([m[1] for m in meth], fontsize=7); ax.set_ylim(0, 1.12); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.set_ylabel("Rate")
ax.set_title("(b) Nemotron-Nano-9B at 4k: writing the state back", fontweight="bold", fontsize=9)
ax.legend(handles=[mpatches.Patch(color="#666", label="rule violation (lower is better)"), mpatches.Patch(facecolor="#666", alpha=.35, hatch="///", edgecolor="white", label="document QA (higher is better)")],
          fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.235), ncol=1, frameon=False)
plt.tight_layout(); save(fig, "figure1_overview")
