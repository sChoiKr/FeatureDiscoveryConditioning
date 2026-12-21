"""Tables of Experiments 1-5 and the plot true kappa against reported kappa, from results/.
usage: python make_tables.py [--into ../../main.tex]
Writes output/*.tex and output/preview.tex (compile it with pdflatex in output/).  With --into, the tables and the plot
are also written into that file, between the lines "%% BEGIN <name> ..." and "%% END <name>"."""
import argparse
import json
from pathlib import Path

import numpy as np

import run_all as R
from run_all import CONFIGS, KAPPAS, SEEDS

OUTPUT = R.HERE.parent / "output"
METHODS = [("vanilla", "Vanilla BSF"), ("sasa", "SASA"), ("sae", "TopK SAE"), ("sae+cluster", "SAE with clustering"),
           ("grassmannian", "Grassmannian BSF"), ("group_lasso", "Group Lasso BSF")]
NAMES = {"plane_line": ("tab:exp1", "Experiment 1 (plane and line)", "Exp.~1: plane and line"),
         "three_lines": ("tab:exp2", "Experiment 2 (three lines)", "Exp.~2: three lines"),
         "two_planes": ("tab:exp3", "Experiment 3 (two planes)", "Exp.~3: two planes")}
LR = {}                                                           # filled by main: the chosen learning rates
KAPPA_NOTE = (r"In parentheses: median $\kappa_{\mathrm{used}}$ / median $\kappa_{\mathrm{decoder}}$ "
              r"among cases with the corresponding error. Undefined values are excluded from medians; "
              r"reported condition numbers are capped at $10^6$. Merging and splitting may overlap. ")
R2_NOTE = (r"In grey: the minimum over features of the mean $R^2$ over runs, "
           r"for the best single candidate and the assigned candidate set, respectively. "
           r"An undefined aggregate is shown as --. Other failure means neither correct, merged, nor split.")
CAPTIONS = {
    "tab:exp1": r"""Experiment 1 (plane and line), $n=64$: number of runs out of 6 that are correct, falsely merged $P$ and $L$, and falsely split $P$. In parentheses: median reported condition number of the runs with this error, to be compared with the true $\kappa$ on top. In grey: the smallest $R^2$ among the features (mean over the runs).""",
    "tab:exp2": r"""Experiment 2 (three lines), $n=64$: number of runs out of 6 that are correct, falsely merged and falsely split. In parentheses: median reported condition number of the runs with this error, to be compared with the true $\kappa$ on top. In grey: the smallest $R^2$ among the features (mean over the runs).""",
    "tab:exp3": r"""Experiment 3 (two planes), $n=64$: number of runs out of 6 that are correct, falsely merged and falsely split. In parentheses: median reported condition number of the runs with this error, to be compared with the true $\kappa$ on top. In grey: the smallest $R^2$ among the features (mean over the runs).""",
    "tab:exp4": r"""Experiment 4: number of groups out of 12 (4 groups, 3 runs) with each error, and in parentheses the median reported condition number of these groups. Third row: groups with a shared candidate that holds the common line and none of the members' own directions. In the easy version the same features are taken as ``groups'' but share nothing; it is the control. In grey: mean $R^2$ of these features.""",
    "tab:exp5": r"""Experiment 5, TopK SAE with 128 to 1024 directions, $n=64$: number of runs out of 3, and in parentheses the median reported condition number of the runs with this error. In grey: smallest $R^2$ among the features.""",
    "fig:kappa": r"""The three plots summarize the experiments 1--3. Every point is one run. Points below the line report a smaller condition number for the recovered features than the truth. The plots shows runs of methods that are correct in at least 4 of 6 runs at $\kappa=1$ (Experiment~1: Vanilla BSF, SASA, TopK SAE; Experiment~2: Vanilla BSF, SASA, TopK SAE, SAE with clustering, Grassmannian BSF; Experiment~3: Vanilla BSF, SASA, TopK SAE). A bias towards the lower half of the plots is visible.""",
}


def base(method):
    return "sae" if method == "sae+cluster" else method


def load(job):
    f = R.path(job)

    if not f.exists():
        return None
        
    result = json.loads(f.read_text())

    required = {
        "kappa_used",
        "kappa_decoder",
        "assigned_r2",
        "matching_collision",
        "assignment_collision",
        "total_decoder_dim",
        "total_used_dim",
        "total_true_dim",
        "n_candidates",
        "correct",
        "merged", 
        "split", 
        "r2", 
        "kappa_true", 
        "reacting"
    }

    for method, _ in METHODS:
        if method not in result:
            continue

        records = result[method]

        if isinstance(records, dict):
            records = [records]
            
        for record in records:
            missing = required - record.keys()

            if missing:
                raise ValueError(
                    f"Outdated scoring result: {f}. "
                    f"Missing fields: {sorted(missing)}"
                )
    return result
    

def synth(config, kappa, method, seed, **extra):
    return load(R.synth(config, kappa, base(method), seed, LR[("synth", base(method))], **extra))


def runs(config, method, kappa):
    found = (synth(config, kappa, method, s) for s in SEEDS["exp123"])
    return [r[method] for r in found if r]


def available(config):
    return [(m, n) for m, n in METHODS if all(len(runs(config, m, k)) == len(SEEDS["exp123"]) for k in KAPPAS)]


def passes(config, method):
    return sum(r["correct"] for r in runs(config, method, 1)) >= 4


def finite_values(values):
    return [
        float(v) for v in values
        if v is not None and np.isfinite(v)
    ]

def median_text(values):
    valid = finite_values(values)
    if not valid:
        return "--"
    return f"{np.median(valid):.1f}"

def error_cell(rs, key):
    hit = [r for r in rs if r[key]]
    if not hit:
        return "0"
    used = median_text([
        r["kappa_used"] for r in hit
    ])
    decoder = median_text([
        r["kappa_decoder"] for r in hit
    ])

    
    return f"{len(hit)} ({used}/{decoder})"


def grey(value):
    return rf"\textcolor{{figgray}}{{{value}}}"


def rows(rs, label):
    """correct / falsely merged / falsely split for every kappa; rs[kappa] is a list of results."""
    return [
        label + " & correct & " 
        + " & ".join(
            str(sum(r["correct"] for r in rs[k])) for k in KAPPAS
        ) + r" \\",
        
        " & falsely merged & " 
        + " & ".join(
            error_cell(rs[k], "merged") 
            for k in KAPPAS
        ) + r" \\",
        
        " & falsely split & " 
        + " & ".join(
            error_cell(rs[k], "split") 
            for k in KAPPAS
        ) + r" \\",
    
        "& other failure & "
        + " & ".join(
            str(sum(
                not r["correct"]
                and not r["merged"]
                and not r["split"]
                for r in rs[k]
            ))
            for k in KAPPAS
        ) + r" \\"
    ]


def smallest_r2(rs, key="r2"):
    """Mean R^2 of every feature over the runs, then the smallest."""
    if not rs:
        return grey("--")
    values = np.asarray(
        [r[key] for r in rs],
        dtype=np.float64
    )

    if not np.all(np.isfinite(values)):
        return grey("--")
        
    return grey(
        f"{values.mean(axis=0).min():.2f}"
    )


def table(config):
    label = NAMES[config][0]
    out = [r"\begin{table}[ht]", r"\centering", r"\caption{" + CAPTIONS[label] + "}", r"\label{" + label + "}",
           r"\medskip", r"\small", r"\begin{tabular}{ll|cccccc}", r"\hline",
           r" & true $\kappa$ & " + " & ".join(map(str, KAPPAS)) + r" \\", r"\hline"]
    for m, name in available(config):
        rs = {k: runs(config, m, k) for k in KAPPAS}
        out += rows(rs, name)
        out.append(
            r" & \textcolor{figgray}{smallest $R^2$} & " 
            + " & ".join(
                smallest_r2(rs[k], "r2") 
                for k in KAPPAS
            ) 
            + r" \\"
        )
        out.append(
            r" & \textcolor{figgray}{assigned $R^2$} & "
            + " & ".join(
                smallest_r2(rs[k], "assigned_r2")
                for k in KAPPAS
            )
            + r" \\"
        )
        out.append(r"\hline")
    out += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


# outcome of a run: label, colour, mark, horizontal offset (so that the marks do not hide each other)
OUTCOMES = [("correct", "figblue", "o", 0.89), ("falsely merged", "figred", "triangle*", 0.945),
            ("falsely split", "figpurple", "square*", 1.0), ("merged and split", "black", "diamond*", 1.06),
            ("other", "figgray", "x", 1.12)]


def outcome(r):
    if r["merged"] and r["split"]:
        return "merged and split"
    return "falsely merged" if r["merged"] else "falsely split" if r["split"] else "correct" if r["correct"] else "other"


def figure(metric="kappa_used"):
    metric_label = (
        r"\kappa_{\mathrm{used}}"
        if metric == "kappa_used"
        else r"\kappa_{\mathrm{decoder}}"
    )
    fig_label = (
        "fig:kappa"
        if metric == "kappa_used"
        else "fig:kappa_decoder"
    )
    selected = {
        config: [
            m for m, _ in available(config)
            if passes(config, m)
        ]
        for config in CONFIGS
    }
    all_kappas = finite_values([
        r[key]
        for config in CONFIGS
        for m in selected[config]
        for k in KAPPAS
        for r in runs(config, m, k)
        for key in ("kappa_used", "kappa_decoder")
    ])

    ymax = max([26.0] + all_kappas) * 1.1
    
    out = [r"\begin{figure}[ht]", r"\centering", r"\begin{tikzpicture}",
           r"\begin{groupplot}[group style={group size=3 by 1, horizontal sep=4mm, yticklabels at=edge left},",
           r"  width=0.39\textwidth, height=5cm, xmode=log, ymode=log, xmin=0.8, xmax=26, ymin=0.9," 
           + f" ymax={ymax:.6g},",
           r"  xtick={1,2,3,5,10,20}, xticklabels={1,2,3,5,10,20},",
           r"  xlabel={true $\kappa$}, tick label style={font=\scriptsize}, label style={font=\small},",
           r"  title style={font=\small}, legend style={font=\scriptsize, draw=none, legend columns=6,",
           r"  /tikz/every even column/.append style={column sep=2mm}}]"]
    for i, config in enumerate(CONFIGS):
        title = NAMES[config][2]
        extra = (
            ", ylabel={$" + metric_label + "$}" 
            if i == 0
            else ", legend to name=leg:kappa" 
            if i == 1 
            else ""
        )
        out.append(
            r"\nextgroupplot[title={" + title + "}" + extra + "]")
        out.append(
            r"\addplot[figgray, line width=0.7pt, "
            r"no marks, forget plot] "
            r"coordinates {(0.8,0.8) (26,26)};"
        )
        if i == 1:
            out.append(r"\addlegendimage{figgray, line width=0.7pt}\addlegendentry{reported $=$ true}")
        methods = selected[config]
        for label, colour, mark, offset in OUTCOMES:
            pts = [
                f"({k},{r[metric]:.8g})" 
                for k in KAPPAS 
                for m in methods
                for r in runs(config, m, k) 
                if outcome(r) == label
                and r[metric] is not None
                and np.isfinite(r[metric])
                and r[metric] > 0
            ]
            style = f"only marks, mark={mark}, mark size=1.5pt, color={colour}"
            if i == 1:
                out.append(rf"\addlegendimage{{{style}}}\addlegendentry{{{label}}}")
            if pts:
                out.append(rf"\addplot[{style}, forget plot] coordinates {{{' '.join(pts)}}};")

                
    out += [r"\end{groupplot}", r"\end{tikzpicture}", "", r"\pgfplotslegendfromname{leg:kappa}",
            r"\caption{" + CAPTIONS["fig:kappa"] + "}", r"\label{fig:kappa}", r"\end{figure}"]
    return "\n".join(out) + "\n"


def table4():
    def groups(method, hard):
        found = [load(R.zoo(hard, base(method), s, LR[("zoo", base(method))])) for s in SEEDS["exp4"]]
        return [g for r in found for g in r[method]]

    def mean_r2(gs, key="r2"):
        if not gs:
            return "--"
        values = np.asarray(
            [g[key] for g in gs],
            dtype=np.float64
        )

        if not np.all(np.isfinite(values)):
            return "--"
        return f"{values.mean():.2f}"

    easy_all, hard_all = groups("vanilla", 0), groups("vanilla", 1)
    out = [r"\begin{table}[ht]", r"\centering",
           r"\caption{" + CAPTIONS["tab:exp4"] + "}",
           r"\label{tab:exp4}", r"\medskip", r"\small", r"\begin{tabular}{ll|cc}", r"\hline", r" & & easy (control) & hard \\",
           rf" & true $\kappa$ of a group & {np.median([g['kappa_true'] for g in easy_all]):.1f} & "
           rf"{np.median([g['kappa_true'] for g in hard_all]):.0f} \\", r"\hline"]
    for m, name in METHODS:
        easy, hard = groups(m, 0), groups(m, 1)
        out.append(name + " & falsely merged & " + error_cell(easy, "merged") + " & " + error_cell(hard, "merged") + r" \\")
        out.append(" & falsely split & " + error_cell(easy, "split") + " & " + error_cell(hard, "split") + r" \\")
        out.append(f" & block for the common line & -- & {sum(g['line'] > 0 for g in hard)} " + r"\\")
        out.append(
            r" & \textcolor{figgray}{single $R^2$} & " 
            + grey(mean_r2(easy, "r2")) 
            + " & " 
            + grey(mean_r2(hard, "r2")) 
            + r" \\"
        )
        out.append(
            r" & \textcolor{figgray}{assigned $R^2$} & "
            + grey(mean_r2(easy, "assigned_r2"))
            + " & "
            + grey(mean_r2(hard, "assigned_r2"))
            +r" \\"
        )
        out.append(r"\hline")
    out += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def exp5_runs(config, blocks, kappa):
    extra = {} if blocks == 128 else dict(blocks=blocks)
    return [synth(config, kappa, "sae", s, **extra)["sae"] for s in SEEDS["exp5"]]


def table5():
    out = [r"\begin{table}[ht]", r"\centering",
           r"\caption{" + CAPTIONS["tab:exp5"] + "}",
           r"\label{tab:exp5}", r"\medskip", r"\footnotesize", r"\begin{tabular}{ll|cccccc}", r"\hline",
           r"directions & true $\kappa$ & " + " & ".join(map(str, KAPPAS)) + r" \\", r"\hline"]
    for config, title in (("three_lines", "three lines"), ("two_planes", "two planes")):
        out.append(r"\multicolumn{8}{l}{\emph{" + title + r"}} \\")
        for b in (64, 128, 256, 512):
            rs = {k: exp5_runs(config, b, k) for k in KAPPAS}
            out += rows(rs, str(2 * b))
            out.append(
                r" & \textcolor{figgray}{single $R^2$} & " 
                + " & ".join(
                    smallest_r2(rs[k], "r2") 
                    for k in KAPPAS
                ) 
                + r" \\"
            )
            out.append(
                r" & \textcolor{figgray}{assigned $R^2$} & " 
                + " & ".join(
                    smallest_r2(rs[k], "assigned_r2")
                    for k in KAPPAS
                )
                + r" \\"
            )
            out.append(r"\hline")
    out += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def numbers_in_the_text():
    """Statements of the paper that are not in a table."""
    def same(r):
        return r["vanilla"]["matching_collision"]

    print("\nExperiment 1, further checks (P and L have the same matched candidate):")
    for label, extra in (("random start", {}), ("start at the truth", dict(init="truth"))):
        rs = [synth("plane_line", 20, "vanilla", s, **extra) for s in SEEDS["truth"]]
        print(f"  kappa 20, {label}: {sum(map(same, rs))} of {len(rs)}, validation errors "
              + ", ".join(f"{r['val']:.2f}" for r in rs))
    for b in (96, 256):
        for k in (10, 20):
            rs = [synth("plane_line", k, "vanilla", s, blocks=b) for s in SEEDS["blocks"]]
            print(f"  {b} blocks, kappa {k}: {sum(map(same, rs))} of {len(rs)}")
    worst = min(min(synth(c, k, "vanilla", s)["oracle"]) for c in CONFIGS for k in KAPPAS for s in SEEDS["exp123"])
    print(f"Least squares with the true spaces and active sets, smallest R^2: {worst:.4f}")
    counts = {(2 * b, k): [r["reacting"] for r in exp5_runs("two_planes", b, k)] for b in (64, 128, 256, 512)
              for k in (5, 10, 20)}
    print("Experiment 5, two planes, kappa >= 5, directions that react:", sorted({n for v in counts.values() for n in v}))
    print("\nConditioning and dimension diagnostics:")

    for config in CONFIGS:
        for method, _ in available(config):
            for k in KAPPAS:
                rs = runs(config, method, k)

                print(
                    config,
                    method,
                    f"true kappa={k}",
                    "used kappa=",
                    median_text([
                        r["kappa_used"] for r in rs
                    ]),
                    "decoder kappa=",
                    median_text([
                        r["kappa_decoder"] for r in rs
                    ]),
                    "used dim=",
                    np.median([
                        r["total_used_dim"] for r in rs
                    ]),
                    "decoder dim=",
                    np.median([
                        r["total_decoder_dim"] for r in rs
                    ]),
                    "true dim=",
                    np.median([
                        r["total_true_dim"] for r in rs
                    ]),
                    "candidates=",
                    np.median([
                        r["n_candidates"] for r in rs
                    ]),
                    "assignment collisions=",
                    sum(
                        r["assignment_collision"] for r in rs
                    ),
                    "undefined used kappa=",
                    sum(
                        r["kappa_used"] is None for r in rs
                    )
                )

PREVIEW = r"""\documentclass{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath,tikz,pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\definecolor{figblue}{RGB}{0,114,178}
\definecolor{figred}{RGB}{213,94,0}
\definecolor{figpurple}{RGB}{140,70,160}
\definecolor{figgray}{RGB}{110,110,110}
\begin{document}
INPUTS
\end{document}
"""


def put(text, name, content):
    begin, end = f"%% BEGIN {name} (", f"%% END {name}"
    a = text.index("\n", text.index(begin)) + 1
    return text[:a] + content + text[text.index(end):]


def main(into=None):
    LR.update(R.learning_rates())
    parts = {NAMES[c][0]: table(c) for c in CONFIGS}
    parts["fig:kappa"] = figure("kappa_used")
    parts["fig:kappa_decoder"] = figure("kappa_decoder")
    parts["tab:exp4"] = table4()
    parts["tab:exp5"] = table5()
    OUTPUT.mkdir(exist_ok=True)
    files = []
    for name, content in parts.items():
        files.append(name.replace(":", "_") + ".tex")
        (OUTPUT / files[-1]).write_text(content)
    (OUTPUT / "preview.tex").write_text(PREVIEW.replace("INPUTS", "\n".join(rf"\input{{{f}}}\clearpage" for f in files)))
    if into:                                        # the figure is in tables.tex, next to main.tex
        for name, content in parts.items():
            tex = Path(into)
            if f"%% BEGIN {name} (" not in tex.read_text():
                tex = tex.parent / "tables.tex"
            tex.write_text(put(tex.read_text(), name, content))
    numbers_in_the_text()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--into", help="also write the tables and the plot into this .tex file")
    main(ap.parse_args().into)
