"""Figure, table and numbers for the alternative arrangements (run_alternatives.py first).

usage: python make_alternatives.py    writes ../output/fig_alt.pdf, tab_alt.tex and prints the numbers."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run_alternatives import KAPPAS, QS, RESULTS, SEEDS, path  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
BLUE, RED, PURPLE, GRAY, GREEN = "#0072B2", "#D55E00", "#AA4499", "#64748B", "#009E73"
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "legend.frameon": False})


def runs(k, q):
    return [json.loads(path(k, q, s).read_text()) for s in SEEDS if path(k, q, s).exists()]


def tilts(r):
    return {v["t"]: v for n, v in r["variants"].items() if n.startswith("tilted")}


def best_tilt(r):
    ts = tilts(r)
    if not ts:
        return None
    return min(ts.values(), key=lambda v: v["loss"])


def avg(rs, fn):
    v = [fn(r) for r in rs]
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


SERIES = (("true, consistent", PURPLE, "^", "true arrangement, consistent"),
          ("tilted", GREEN, "D", "best tilted arrangement, consistent"),
          ("merged", RED, "s", "merged (block of $P$ serves $L$)"),
          ("true, free", BLUE, "o", "true arrangement, free encoder"))


def get(r, name, key):
    v = best_tilt(r) if name == "tilted" else r["variants"].get(name)
    return None if v is None else v.get(key)


def figure(q=0.0, name="fig_alt"):
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.0), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    k = np.array(KAPPAS)
    for n, col, mk, lab in SERIES:
        kw = dict(color=col, marker=mk, ms=3.5, lw=1.2, mec="white", mew=0.5)
        ax[0].plot(k, [avg(runs(x, q), lambda r: get(r, n, "loss")) for x in k], label=lab, **kw)
        ax[1].plot(k, [avg(runs(x, q), lambda r: get(r, n, "FE")) for x in k], **kw)
        ax[1].plot(k, [avg(runs(x, q), lambda r: get(r, n, "NT")) for x in k], **dict(kw, ls=":", mfc="white"))
    rs = runs(20, q)
    ts = sorted(tilts(rs[0]))
    kc = [avg(rs, lambda r: tilts(r)[t]["kappa_C"]) for t in ts]
    ax[2].plot(kc, [avg(rs, lambda r: tilts(r)[t]["loss"]) for t in ts], color=GREEN, marker="D", ms=3.5, lw=1.2,
               mec="white", mew=0.5)
    ax[2].plot([20], [avg(rs, lambda r: r["variants"]["true, consistent"]["loss"])], color=PURPLE, marker="^", ms=5)
    for n, col, lab, dy in (("merged", RED, "merged", 1.12), ("true, free", BLUE, "true, free encoder", 0.88)):
        y = avg(rs, lambda r: r["variants"][n]["loss"])
        ax[2].axhline(y, color=col, lw=0.9, ls="--")
        ax[2].text(1.05, y * dy, lab, color=col, fontsize=6.5, va="center")
    ax[2].text(17, avg(rs, lambda r: r["variants"]["true, consistent"]["loss"]) * 0.82, "true,\nconsistent",
               color=PURPLE, fontsize=6.5, ha="center", va="top")
    ax[2].set_xscale("log")
    ax[2].set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax[2].set_xlabel(r"$\kappa_C$ of the recovered arrangement")
    ax[2].set_title(r"true $\kappa=20$: loss against $\kappa_C$", loc="left", fontsize=8)
    for a in ax[:2]:
        a.set_xscale("log")
        a.set_xticks(KAPPAS, [str(x) for x in KAPPAS])
        a.set_xlabel(r"true $\kappa$")
    for a in ax:
        a.set_yscale("log")
        a.minorticks_off()
        a.grid(axis="y", color="#e5e7eb", lw=0.5)
    ax[0].set_yticks([2, 3, 5, 10], ["2", "3", "5", "10"])
    ax[2].set_yticks([2, 3, 5, 10], ["2", "3", "5", "10"])
    ax[2].set_ylim(1.55, 13)
    ax[1].set_yticks([0.05, 0.1, 1, 10], ["0.05", "0.1", "1", "10"])
    ax[0].set_title("loss", loc="left", fontsize=8)
    ax[1].set_title("FE (solid) and NT (dotted)", loc="left", fontsize=8)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")


def f(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace("-0.00", "0.00")


def table():
    out = [r"\begin{tabular}{c|rrr|rrrr|rrr|rrr}", r"\toprule",
           r" & \multicolumn{3}{c|}{true, consistent} & \multicolumn{4}{c|}{best tilted, consistent} & "
           r"\multicolumn{3}{c|}{merged} & \multicolumn{3}{c}{true, free encoder} \\",
           r"$\kappa$ & FE & NT & loss & $\kappa_C$ & FE & NT & loss & FE & NT & loss & FE & NT & loss \\", r"\midrule"]
    for q, title in ((0.0, r"$q=0$ (never together)"), (None, "paper's data")):
        out.append(r"\multicolumn{14}{l}{\emph{training data: " + title + r"}} \\")
        for k in KAPPAS:
            rs = runs(k, q)
            cells = [f(avg(rs, lambda r: get(r, "true, consistent", c)), 3 if c == "NT" else 2) for c in ("FE", "NT", "loss")]
            cells += [f(avg(rs, lambda r: get(r, "tilted", "kappa_C")), 1)]
            cells += [f(avg(rs, lambda r: get(r, "tilted", c)), 3 if c == "NT" else 2) for c in ("FE", "NT", "loss")]
            for n in ("merged", "true, free"):
                cells += [f(avg(rs, lambda r: get(r, n, c)), 3 if c == "NT" else 2) for c in ("FE", "NT", "loss")]
            out.append(f"{k} & " + " & ".join(cells) + r" \\")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    (OUT / "tab_alt.tex").write_text("\n".join(out) + "\n")


def numbers():
    for q in QS:
        print("q =", q)
        for k in KAPPAS:
            rs = runs(k, q)
            if not rs:
                continue
            line = f"  kappa {k:2d} n={len(rs)}"
            for n, *_ in SERIES:
                line += f" | {n[:8]:8s} loss {avg(rs, lambda r: get(r, n, 'loss')):6.3f} FE {avg(rs, lambda r: get(r, n, 'FE')):6.3f} NT {avg(rs, lambda r: get(r, n, 'NT')):.3f}"
            bt = [best_tilt(r) for r in rs]
            if bt[0] is not None:
                line += f" | best tilt kappa_C {np.mean([b['kappa_C'] for b in bt]):.2f}"
            consistent_best = []
            for r in rs:
                cands = {"true": r["variants"]["true, consistent"]["loss"], "merged": r["variants"]["merged"]["loss"]}
                b = best_tilt(r)
                if b is not None:
                    cands["tilted"] = b["loss"]
                consistent_best.append(min(cands, key=cands.get))
            line += f" | best of true/tilted/merged: {consistent_best}"
            line += f" | bound(true) {avg(rs, lambda r: r['variants']['true, consistent'].get('bound')):.4f}"
            line += f" | R2 L: true-cons {avg(rs, lambda r: get(r, 'true, consistent', 'r2_L')):.2f} tilt {avg(rs, lambda r: get(r, 'tilted', 'r2_L')):.2f} merged {avg(rs, lambda r: get(r, 'merged', 'r2_L')):.2f} free {avg(rs, lambda r: get(r, 'true, free', 'r2_L')):.2f}"
            line += f" | |corr| max {max(abs(v['corr']) for r in rs for v in r['variants'].values()):.4f}"
            print(line)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure(0.0, "fig_alt")
    figure(None, "fig_alt_paperdata")
    table()
    numbers()
