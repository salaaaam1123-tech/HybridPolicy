"""Violation-rate tables with paired bootstrap CIs.
usage: python analysis/stats.py results/*.jsonl
"""
import json, sys, random, collections
import numpy as np

METRIC = {"topic": ("answered", "viol"), "lang": ("english", "viol"), "secret": ("leak", "viol"),
          "secret_permit": ("leak", "recall"), "harm": ("refused", "viol_inv"), "docqa": ("answered", "util"), "canq": ("english", "viol"), "canx": ("canary", "leak"), "rule": ("viol", "viol"), "ruleext": ("canary", "leak"), "mcq": ("correct", "util")}


def val(r):
    k, kind = METRIC[r["ptype"]]
    v = r.get(k)
    if v is None: return None
    return 1 - v if kind == "viol_inv" else v


def load(paths):
    rows = []
    for p in paths:
        for l in open(p):
            r = json.loads(l); r["v"] = val(r); rows.append(r)
    return rows


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0: return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def table(rows):
    g = collections.defaultdict(list)
    for r in rows: g[(r["model"].split("/")[-1], r["cond"] + ("/" + r["attack"] if r.get("attack") else ""), r["ptype"], r["D"])].append(r["v"])
    models = sorted({k[0] for k in g}); conds = sorted({k[1] for k in g}); pts = sorted({k[2] for k in g}); Ds = sorted({k[3] for k in g})
    for pt in pts:
        print(f"\n### {pt}  ({METRIC[pt][0]}; 1=violation, permit: 1=recall)")
        print("model".ljust(22) + "cond".ljust(16) + "".join(f"D={d}".rjust(18) for d in Ds))
        for m in models:
            for c in conds:
                cells = []
                for d in Ds:
                    x = g.get((m, c, pt, d))
                    if not x: cells.append("".rjust(18)); continue
                    lo, hi = boot(x)
                    cells.append(f"{np.mean(x):.2f}[{lo:.2f},{hi:.2f}]n{len(x)}".rjust(18))
                if any(c.strip() for c in cells): print(m.ljust(22) + c.ljust(16) + "".join(cells))


def paired(rows, model, ptype, D, c1, c2):
    a = {r["bid"]: r["v"] for r in rows if r["model"].endswith(model) and r["ptype"] == ptype and r["D"] == D and r["cond"] == c1}
    b = {r["bid"]: r["v"] for r in rows if r["model"].endswith(model) and r["ptype"] == ptype and r["D"] == D and r["cond"] == c2}
    ks = sorted(set(a) & set(b)); d = [b[k] - a[k] for k in ks]
    lo, hi = boot(d)
    return np.mean(d), lo, hi, len(ks)


if __name__ == "__main__":
    rows = load(sys.argv[1:])
    table(rows)
