"""Figures, tables and numbers of the consistency experiment and the gate comparison (run_consistency.py first).

usage: python make_consistency.py   writes ../output/fig_cons_*.pdf, tab_cons.tex, tab_gate.tex and prints the numbers."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from run_consistency import KAPPAS, QS, RESULTS, SEEDS  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
BLUE, RED, PURPLE, GRAY, GREEN = "#0072B2", "#D55E00", "#AA4499", "#64748B", "#009E73"
STYLE = {"A": (PURPLE, "^", "A: true blocks, consistent"), "B": (BLUE, "o", "B: true blocks, free"),
         "C": (RED, "s", "C: TopK, free")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "legend.frameon": False})

ROWS = {}
for f in RESULTS.glob("*.json"):
    r = json.loads(f.read_text())
    ROWS[(r["model"], r["kappa"], r.get("q"), r["seed"])] = r


def runs(model, kappa, q=0.0):
    return [ROWS[(model, kappa, q, s)] for s in SEEDS if (model, kappa, q, s) in ROWS]


def get(r, key, part="after"):
    d = r["after"]["thm2"] if part == "thm2" else r[part]
    return d.get(key)


def mean(model, kappa, key, q=0.0, part="after"):
    v = [get(r, key, part) for r in runs(model, kappa, q) if get(r, key, part) is not None]
    return float(np.mean(v)) if v else np.nan


def axes_kappa(ax):
    ax.set_xscale("log")
    ax.set_xticks(KAPPAS, [str(k) for k in KAPPAS])
    ax.minorticks_off()
    ax.set_xlabel(r"true $\kappa$")
    ax.grid(axis="y", color="#e5e7eb", lw=0.5)


def fig_consistency(q=0.0, name="fig_cons_exp1"):
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.95))
    k = np.array(KAPPAS)
    for m in "ABC":
        col, mk, lab = STYLE[m]
        kw = dict(color=col, marker=mk, ms=3.5, lw=1.2, mec="white", mew=0.5)
        ax[0].plot(k, [mean(m, x, "loss", q, "thm2") for x in k], label=lab, **kw)
        ax[1].plot(k, [mean(m, x, "FE", q, "thm2") for x in k], **kw)
        ax[1].plot(k, [mean(m, x, "NT", q, "thm2") for x in k], **dict(kw, ls=":", mfc="white"))
        if m != "A":
            ax[2].plot(k, [mean(m, x, "cons_off", q) for x in k], **kw)
            ax[2].plot(k, [mean(m, x, "cons_diag", q) for x in k], **dict(kw, ls=":", mfc="white"))
        ax[3].plot(k, [mean(m, x, "r2_1_alone", q) for x in k], **kw)
    bound = [np.mean([r["theorem"]["bound"] for r in runs("A", x, q)]) for x in k]
    ax[1].plot(k, bound, color=GRAY, lw=0.9, ls="--", label="lower bound of Theorem 2 for A")
    ax[0].set_title("validation loss", loc="left", fontsize=8)
    ax[1].set_title(r"FE (solid), NT (dotted)", loc="left", fontsize=8)
    ax[2].set_title(r"$\mathcal{E}_{\mathrm{cons}}$: $i\neq j$ (solid), $i=j$ (dotted)", loc="left", fontsize=8)
    ax[3].set_title(r"$R^2$ of $L$ where $L$ is alone", loc="left", fontsize=8)
    for a in ax[:2]:
        a.set_yscale("log")
    ax[0].set_yticks([2, 3, 5, 10], ["2", "3", "5", "10"])
    ax[3].set_ylim(-1.05, 1.05)
    lowA = mean("A", KAPPAS[-1], "r2_1_alone", q)
    if lowA < -1:
        ax[3].text(12.5, -0.8, f"A: {lowA:.1f}\nat $\\kappa={KAPPAS[-1]}$", fontsize=6.5, color=PURPLE, ha="left")
    ax[3].axhline(0, color=GRAY, lw=0.5)
    for a in ax:
        axes_kappa(a)
    h, lab = ax[0].get_legend_handles_labels()
    h2, l2 = ax[1].get_legend_handles_labels()
    fig.legend(h + h2[-1:], lab + l2[-1:], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")


GATES = (("C", "TopK (Vanilla BSF)", RED), ("GL", "threshold (Group Lasso BSF)", GREEN),
         ("B", "true active blocks", BLUE))


def fig_gate():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 1.9), gridspec_kw=dict(width_ratios=[3, 2, 1.3]))
    keys = [("fire_0_on_1alone", "$P$ block on\n$L$-alone points"), ("fire_1_on_1alone", "$L$ block on\n$L$-alone points"),
            ("fire_1_on_0alone", "$L$ block on\n$P$-alone points")]
    w = 0.26
    for i, (m, lab, col) in enumerate(GATES):
        v = [mean(m, 20, k) for k, _ in keys]
        b = ax[0].bar(np.arange(3) + (i - 1) * w, v, w, color=col, label=lab)
        ax[0].bar_label(b, [f"{x:.0%}" for x in v], fontsize=6, padding=1)
        v = [mean(m, 20, "r2_1_alone"), mean(m, 20, "r2_1_together")]
        b = ax[1].bar(np.arange(2) + (i - 1) * w, v, w, color=col)
        ax[1].bar_label(b, [f"{x:.2f}".replace("-0.00", "0.00") for x in v], fontsize=6, padding=1)
        v = [mean(m, 20, "loss")]
        b = ax[2].bar([(i - 1) * w], v, w, color=col)
        ax[2].bar_label(b, [f"{x:.2f}" for x in v], fontsize=6, padding=1)
    ax[0].set_xticks(range(3), [l for _, l in keys])
    ax[0].set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    ax[0].set_title("share of points where the block fires", loc="left", fontsize=8)
    ax[1].set_xticks(range(2), ["$L$ alone", "$P$ and $L$\ntogether"])
    ax[1].set_title(r"$R^2$ of $L$ from its own block", loc="left", fontsize=8)
    ax[1].axhline(0, color=GRAY, lw=0.5)
    ax[2].set_xticks([])
    ax[2].set_ylim(0, 6.2)
    ax[0].set_ylim(0, 1.12)
    ax[2].set_title("validation loss", loc="left", fontsize=8)
    for a in ax:
        a.grid(axis="y", color="#e5e7eb", lw=0.5)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_cons_gate.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_cons_gate.png", dpi=200, bbox_inches="tight")


def f(x, nd=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace("-0.00", "0.00")


def tab_consistency():
    out = [r"\begin{tabular}{clrrrrrrrrc}", r"\toprule",
           r"$\kappa$ & model & loss & FE & NT & corr. & $\mathcal E_{\mathrm{cons}}^{i=j}$ & "
           r"$\mathcal E_{\mathrm{cons}}^{i\neq j}$ & $R^2_L$ alone & $R^2_L$ together & merged \\", r"\midrule"]
    for q, title in ((0.0, r"$q=0$ (never together)"), (None, "paper's data")):
        out.append(r"\multicolumn{11}{l}{\emph{training data: " + title + r"}} \\")
        for k in KAPPAS:
            for i, m in enumerate("ABC"):
                rs = runs(m, k, q)
                merged = sum(r["scoring"]["matched"][0] == r["scoring"]["matched"][1] for r in rs)
                cells = [f(mean(m, k, c, q, "thm2"), 3 if c in ("NT", "corr") else 2) for c in ("loss", "FE", "NT", "corr")]
                cells += [f(mean(m, k, c, q)) for c in ("cons_diag", "cons_off", "r2_1_alone", "r2_1_together")]
                cells.append("--" if m == "A" else f"{merged}/{len(rs)}")
                out.append((f"{k}" if i == 0 else "") + f" & {m} & " + " & ".join(cells) + r" \\")
            out.append(r"\addlinespace[1pt]")
        out.append(r"\midrule")
    out[-1] = r"\bottomrule"
    out.append(r"\end{tabular}")
    (OUT / "tab_cons.tex").write_text("\n".join(out) + "\n")


def tab_gate():
    """One column per gate, one row per measurement (kappa = 20, q = 0)."""
    rows = [("validation loss after training", lambda m, rs: f(mean(m, 20, "loss", part="thm2"))),
            ("mean number of active blocks", lambda m, rs: f(mean(m, 20, "l0"))),
            ("$P$ block fires on $L$-alone points", lambda m, rs: f"{100 * mean(m, 20, 'fire_0_on_1alone'):.0f}\\%"),
            ("$L$ block fires on $L$-alone points", lambda m, rs: f"{100 * mean(m, 20, 'fire_1_on_1alone'):.0f}\\%"),
            ("$L$ block fires on $P$-alone points", lambda m, rs: f"{100 * mean(m, 20, 'fire_1_on_0alone'):.0f}\\%"),
            ("$R^2$ of $L$ where $L$ is alone", lambda m, rs: f(mean(m, 20, "r2_1_alone"))),
            ("$R^2$ of $L$ where $P$ and $L$ are together", lambda m, rs: f(mean(m, 20, "r2_1_together"))),
            ("support changes when the noise is drawn again", lambda m, rs: f"{100 * mean(m, 20, 'support_changes', part='thm2'):.0f}\\%"),
            ("correction term of Theorem 2", lambda m, rs: f(mean(m, 20, "corr", part="thm2"), 3)),
            ("$\\pi_P$, $\\pi_L$ on the featurizer's own support",
             lambda m, rs: f"{np.mean([r['after']['thm2']['pi_own'][0] for r in rs]):.3f}, {np.mean([r['after']['thm2']['pi_own'][1] for r in rs]):.3f}"),
            ("runs in which $P$ and $L$ share a match",
             lambda m, rs: f"{sum(r['scoring']['matched'][0] == r['scoring']['matched'][1] for r in rs)}/{len(rs)}")]
    out = [r"\begin{tabular}{lccc}", r"\toprule",
           r" & TopK & threshold & true active blocks \\",
           r" & (Vanilla BSF) & (Group Lasso BSF) & (both) \\", r"\midrule"]
    for lab, fn in rows:
        out.append(lab + " & " + " & ".join(fn(m, runs(m, 20)) for m, _, _ in GATES) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_gate.tex").write_text("\n".join(out) + "\n")


def numbers():
    print("Theorem 2 split on validation data from the training distribution (means of three seeds)")
    for q in QS:
        for k in KAPPAS:
            for m in "ABC":
                rs = runs(m, k, q)
                if not rs:
                    continue
                t = [r["after"]["thm2"] for r in rs]
                print(f"  q={'paper' if q is None else q} k={k:2d} {m}: loss {np.mean([x['loss'] for x in t]):6.3f} "
                      f"FE {np.mean([x['FE'] for x in t]):6.3f} NT {np.mean([x['NT'] for x in t]):.3f} "
                      f"corr {np.mean([x['corr'] for x in t]):+.4f} (max |.| {max(abs(x['corr']) for x in t):.4f}) "
                      f"support changes {np.mean([x['support_changes'] for x in t]):.1%} "
                      f"pi_own {np.round(np.mean([x['pi_own'] for x in t], 0), 4).tolist()}  "
                      f"cons {mean(m, k, 'cons_diag', q):.3f}/{mean(m, k, 'cons_off', q):.3f}  "
                      f"R2L {mean(m, k, 'r2_1_alone', q):.2f}/{mean(m, k, 'r2_1_together', q):.2f}  "
                      f"bound {np.mean([r['theorem']['bound'] for r in rs]):.4f}  "
                      f"merged {sum(r['scoring']['matched'][0] == r['scoring']['matched'][1] for r in rs)}/{len(rs)}")
    for q in QS:
        print("loss(A) - loss(B) split as in Theorem 2, q =", q)
        for k in KAPPAS:
            d = {c: mean("A", k, c, q, "thm2") - mean("B", k, c, q, "thm2") for c in ("loss", "FE", "NT", "corr")}
            print(f"  kappa {k:2d}: {d['loss']:7.3f} = FE {d['FE']:7.3f} + NT {d['NT']:6.3f} + corr {d['corr']:+.4f}   /kappa^2 {d['loss'] / k ** 2:.4f}")
    print("gate comparison, kappa = 20, q = 0")
    for m, lab, _ in GATES:
        rs = runs(m, 20)
        print(f"  {lab:28s} n={len(rs)} loss {mean(m, 20, 'loss', part='thm2'):.2f} L0 {mean(m, 20, 'l0'):.2f} "
              f"support changes {mean(m, 20, 'support_changes', part='thm2'):.1%} corr {mean(m, 20, 'corr', part='thm2'):+.4f} "
              f"fire P|L {mean(m, 20, 'fire_0_on_1alone'):.2f} L|L {mean(m, 20, 'fire_1_on_1alone'):.2f} "
              f"R2 L {mean(m, 20, 'r2_1_alone'):.2f}/{mean(m, 20, 'r2_1_together'):.2f} "
              f"shared {sum(r['scoring']['matched'][0] == r['scoring']['matched'][1] for r in rs)}/{len(rs)}")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig_consistency(0.0, "fig_cons_exp1")
    fig_consistency(None, "fig_cons_exp1_paperdata")
    fig_gate()
    tab_consistency()
    tab_gate()
    numbers()
