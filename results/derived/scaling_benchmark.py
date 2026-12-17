"""Runtime and scaling benchmark of kfactors on simulated factor panels.

How long does one call take as the panel grows? Two grids of simulated panels
(``kfactors.sim.simulate``: 4 pervasive factors, Gaussian noise, fixed seed):

* grid A: n = 250 observations (rows), p = 50 ... 2000 series (columns);
* grid B: p = 250 series, n = 100 ... 2000 observations.

Methods: each of the nine rules through ``kfactors.select_k(X, rule)`` with default settings
(``kmax=20``, correlation matrix; ``random_state=0`` so ``parallel`` is reproducible),
``kfactors.report.report(X)`` with default settings (all rules + 200 bootstrap draws) at three
sizes, and the third-party baselines in ``kfactors.baselines`` (scikit-learn, statsmodels,
optht; ``horns_parallel`` only if ``horns`` is installed). A method that cannot be applied
(e.g. ``sklearn_mle`` when n < p) is recorded with status ``fails`` and no time.

Timing: wall clock (``time.perf_counter``) of one call on a ready-made panel (data simulation
is not timed), garbage collector off during the call. Every (method, size) cell gets one
warm-up call, then ``--repeats`` timed calls (default 5); median, min and max are reported.
Slow cells: if the warm-up call takes at least ``SLOW_S`` seconds it is kept as the first
timed sample (one-off start-up costs are negligible at that scale) and the number of samples
is reduced to fit ``--cell-budget`` seconds (at least 1).

Outputs in <outdir>: scaling.csv, scaling.md (tables, fitted exponents, environment),
scaling.png and scaling.pdf (log-log time vs p and time vs n, 11 inches wide, for slides) and
scaling_report.pdf (the same figure 5.5 inches wide, for a single-column report page).

Usage: python scaling_benchmark.py <outdir> [--quick] [--repeats R] [--cell-budget S]
       python scaling_benchmark.py <outdir> --replot
       --quick runs a small smoke grid (a few seconds) instead of the full grids;
       --replot only redraws the figures from an existing <outdir>/scaling.csv.
"""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import os
import platform
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import kfactors
from kfactors import RULES, baselines, select_k
from kfactors.report import report
from kfactors.sim import SimSpec, simulate

SEED = 0
TRUE_K = 4
SLOW_S = 2.0           # a warm-up call this slow is kept as the first timed sample

# name -> (n, p) lists of the two grids, the report() sizes and the smallest size used in
# the exponent fits; the quick (smoke) grid exercises every code path in a few seconds.
FULL = {
    "A": [(250, p) for p in (50, 100, 250, 500, 1000, 2000)],
    "B": [(n, 250) for n in (100, 250, 500, 1000, 2000)],
    "report": [(250, 250), (250, 1000), (1000, 250)],
    "fit_min": 250,
}
QUICK = {
    "A": [(100, p) for p in (50, 100, 200, 400)],
    "B": [(n, 100) for n in (100, 200, 400)],
    "report": [(100, 100)],
    "fit_min": 100,
}
GRID_TEXT = {
    "A": "grid A: n fixed, p varies",
    "B": "grid B: p fixed, n varies",
}

RULE_NAMES = list(RULES)                    # registry order (the nine rules)
SPECTRUM_RULES = [r for r in RULE_NAMES if r != "parallel"]

# label -> callable(X) -> int | None; None means "cannot be applied" (a warning says why)
BASELINES = {
    "sklearn_variance_share": baselines.sklearn_variance_share,
    "sklearn_mle": baselines.sklearn_mle,
    "statsmodels_bai_ng": baselines.statsmodels_bai_ng,
    "optht_threshold": baselines.optht_threshold,
}
try:  # optional; not part of the project environment (needs numpy < 2)
    import horns  # noqa: F401
    BASELINES["horns_parallel"] = baselines.horns_parallel
    HORNS_NOTE = None
except ImportError:
    HORNS_NOTE = "horns_parallel skipped: the optional package horns is not installed."


def method_calls() -> dict:
    """label -> (kind, callable(X) -> int | None)."""
    calls = {}
    for r in RULE_NAMES:
        calls[r] = ("rule", lambda X, r=r: select_k(X, r, random_state=0).k)
    calls["report"] = ("report", lambda X: report(X).recommended["k"])
    for label, fn in BASELINES.items():
        calls[label] = ("baseline", fn)
    return calls


# --------------------------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------------------------

def _one_call(fn, X):
    """(seconds, returned value, first warning message) of one call, gc disabled."""
    gc.collect()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gc.disable()
        try:
            t0 = time.perf_counter()
            out = fn(X)
            dt = time.perf_counter() - t0
        finally:
            gc.enable()
    msg = str(caught[0].message) if caught else ""
    return dt, out, msg


def time_cell(fn, X, repeats: int, budget: float) -> dict:
    """Warm-up + timed repeats of ``fn(X)``; status ``fails`` if it raises or returns None."""
    try:
        t_warm, out, msg = _one_call(fn, X)
    except Exception as exc:  # any failure is a benchmark outcome
        return {"status": "fails", "times": [], "k": None,
                "note": f"{type(exc).__name__}: {exc}"}
    if out is None:
        return {"status": "fails", "times": [], "k": None, "note": msg or "returned None"}
    if t_warm >= SLOW_S:
        times = [t_warm]
        n_more = max(1, min(repeats, int(budget // t_warm))) - 1
    else:
        times, n_more = [], repeats
    times += [_one_call(fn, X)[0] for _ in range(n_more)]
    return {"status": "ok", "times": times, "k": int(out), "note": msg}


# --------------------------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------------------------

def _cpu_model() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or platform.machine()


def _version(dist: str) -> str:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _blas() -> str:
    try:
        deps = np.show_config(mode="dicts")["Build Dependencies"]
        return f"BLAS {deps['blas']['name']}, LAPACK {deps['lapack']['name']}"
    except Exception:  # informational only
        return "unknown"


def _threadpools() -> str:
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return "threadpoolctl not installed"
    pools = threadpool_info()
    out = "; ".join(f"{p['internal_api']} ({p['user_api']}), {p['num_threads']} threads"
                    for p in pools) or "none detected"
    if not any(p["user_api"] == "blas" for p in pools):
        out += " (numpy's BLAS is not listed, so its thread count is not reported)"
    return out


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


def environment() -> list[tuple[str, str]]:
    env = [
        ("CPU", f"{_cpu_model()}, {os.cpu_count()} logical cores"),
        ("OS", f"{platform.system()} {platform.release()} ({platform.machine()})"),
        ("Python", platform.python_version()),
        ("kfactors", kfactors.__version__),
    ]
    env += [(d, _version(d)) for d in ("numpy", "scipy", "scikit-learn", "statsmodels",
                                       "optht", "pandas")]
    env += [("numpy linear algebra", _blas()),
            ("thread pools (threadpoolctl)", _threadpools()),
            ("thread variables", ", ".join(f"{v}={os.environ.get(v, 'unset')}"
                                           for v in THREAD_VARS))]
    return env


# --------------------------------------------------------------------------------------------
# outputs
# --------------------------------------------------------------------------------------------

def fit_exponent(df: pd.DataFrame, method: str, grid: str, col: str, lo: int) -> float:
    """OLS slope of log(median_s) on log(size) over the ok cells with size >= lo."""
    s = df[(df.method == method) & (df.grid == grid) & (df.status == "ok") & (df[col] >= lo)]
    if len(s) < 2:
        return float("nan")
    return float(np.polyfit(np.log(s[col]), np.log(s["median_s"]), 1)[0])


def _fmt_s(x) -> str:
    if not np.isfinite(x):
        return "fails"
    if x >= 1:
        return f"{x:.3g} s"
    return f"{x * 1e3:.3g} ms"


def _md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def reduced_note(df: pd.DataFrame, repeats: int, budget: float) -> str:
    """Sentence naming the cells that were timed with fewer than ``repeats`` calls."""
    s = df[(df.status == "ok") & (df.repeats < repeats)].drop_duplicates(["method", "n", "p"])
    if s.empty:
        return ""
    cells = "; ".join(f"`{m}` at n x p = {n} x {p} ({r} call{'s' if r > 1 else ''})"
                      for m, n, p, r in s[["method", "n", "p", "repeats"]]
                      .itertuples(index=False))
    return (f"Cells timed with fewer than {repeats} calls because of the {budget:g} s cell "
            f"budget (the cell is kept, with fewer samples): {cells}.")


def wide_table(df: pd.DataFrame, grid: str, col: str, order: list[str]) -> pd.DataFrame:
    s = df[df.grid == grid]
    sizes = sorted(s[col].unique())
    out = []
    for m in order:
        sm = s[s.method == m].set_index(col)
        if sm.empty:
            continue
        row = {"method": m}
        for v in sizes:
            row[f"{col} = {v}"] = _fmt_s(sm.at[v, "median_s"]) if v in sm.index else ""
        out.append(row)
    return pd.DataFrame(out)


def write_markdown(df, cells, cfg, env, order, outdir, args, wall):
    nA = cfg["A"][0][0]
    pB = cfg["B"][0][1]
    lo = cfg["fit_min"]
    k_ref = {}
    for m in order:
        hit = [c for (mm, n, p), c in cells.items() if mm == m and c["status"] == "ok"]
        mid = cells.get((m, nA, pB))
        k_ref[m] = str(mid["k"]) if mid and mid["status"] == "ok" else (
            str(hit[0]["k"]) if hit else "")
    ex = pd.DataFrame([{
        "method": m,
        f"exponent in p (p >= {lo})": f"{fit_exponent(df, m, 'A', 'p', lo):.2f}",
        f"exponent in n (n >= {lo})": f"{fit_exponent(df, m, 'B', 'n', lo):.2f}",
        f"k returned at n = {nA}, p = {pB}": k_ref[m],
    } for m in order]).replace("nan", "n/a")
    off = [m for m in order if k_ref[m] not in ("", str(TRUE_K))]
    known = {"variance_share", "kaiser", "sklearn_variance_share"}
    k_note = ""
    if off:
        k_note = ("Methods that did not return " + str(TRUE_K) + " here: "
                  + ", ".join(f"`{m}` ({k_ref[m]})" for m in off) + ".")
        if set(off) & known:
            k_note += (" `variance_share`, `kaiser` and `sklearn_variance_share` are the "
                       "textbook rules (90% of variance explained, eigenvalue above 1); they "
                       "count noise directions as factors on such panels, which the library's "
                       "own tests check (`tests/test_rules.py::"
                       "test_textbook_baselines_overestimate`); the kfactors versions stop at "
                       "the cap kmax = 20, the scikit-learn version has no cap.")
        if set(off) - known:
            k_note += (" The other methods listed are reported as measured; this benchmark "
                       "times the calls and does not analyse their accuracy.")

    fails = df[df.status != "ok"]
    fail_lines = []
    for (m, st), g in fails.groupby(["method", "status"], sort=False):
        sizes = ", ".join(f"{int(n)} x {int(p)}" for n, p in
                          g[["n", "p"]].drop_duplicates().itertuples(index=False))
        note = next((cells[(m, int(n), int(p))]["note"] for n, p in
                     g[["n", "p"]].itertuples(index=False)), "")
        note = re.sub(r"\s*\(n=\d+, p=\d+\)$", "", note)  # shape of the first cell only
        fail_lines.append(f"* `{m}` {st} at n x p = {sizes}: {note}")

    rep = ", ".join(f"{n} x {p}" for n, p in cfg["report"])
    L = [
        "# Runtime and scaling (simulated panels)",
        "",
        "How long one call takes as the panel grows. A panel has n observations (rows, e.g. "
        "days) and p series (columns, e.g. assets). "
        f"Grid A keeps n = {nA} and grows p; grid B keeps p = {pB} and grows n.",
        "",
        f"Data: `kfactors.sim.simulate(SimSpec(n, p, k={TRUE_K}, regime='pervasive', "
        f"noise='gauss'), random_state={SEED})` (4 strong factors plus Gaussian noise). "
        "Only the call itself is timed, not the simulation.",
        "",
        "Methods: the nine rules through `kfactors.select_k(X, rule, random_state=0)` with "
        "default settings (kmax = 20, correlation matrix); `kfactors.report.report(X)` with "
        "default settings (all nine rules plus 200 bootstrap re-draws) "
        f"at n x p = {rep}; and the third-party baselines in "
        "`kfactors.baselines` (scikit-learn, statsmodels, optht)."
        + (f" {HORNS_NOTE}" if HORNS_NOTE else ""),
        "",
        f"Timing: wall clock, one warm-up call, then the median (min, max in `scaling.csv`) of "
        f"{args.repeats} timed calls with the garbage collector off. Cells whose warm-up call "
        f"took at least {SLOW_S:g} s keep it as the first sample and use fewer calls (at most "
        f"{args.cell_budget:g} s per cell, at least one call); `repeats` in `scaling.csv` is the "
        "number of timed calls actually used. Whole run: "
        f"{wall:.0f} s.",
        "",
    ]
    note = reduced_note(df, args.repeats, args.cell_budget)
    if note:
        L += [note, ""]
    L += [
        "Why the curves look the way they do: the eight rules other than `parallel` read one "
        "eigenvalue spectrum, computed from the smaller of the two Gram matrices "
        "(min(n, p) x min(n, p)), so one call costs about n p min(n, p) + min(n, p)^3 "
        "operations. `parallel` repeats that for 100 shuffled copies of the panel; `report` "
        "runs every rule on the panel and on 200 bootstrap re-draws.",
        "",
        f"## Median time per call, grid A (n = {nA}, p varies)",
        "",
        _md(wide_table(df, "A", "p", order)),
        "",
        f"## Median time per call, grid B (p = {pB}, n varies)",
        "",
        _md(wide_table(df, "B", "n", order)),
        "",
        "ms = milliseconds, s = seconds; `fails` = the method cannot be applied at that "
        "size (see below); an empty cell was not run.",
        "",
        "## Empirical scaling exponents",
        "",
        "Slope of log(median time) on log(size) by least squares over the larger sizes. "
        "Exponent 1: doubling the size doubles the time; exponent 2: it quadruples it. "
        "Over these sizes the smaller side stays fixed, so the min(n, p)^3 "
        "eigen-decomposition is a fixed cost and only the n p min(n, p) part grows. "
        "Exponents well below 1 therefore mean \"the size barely matters over this range\", "
        "not a general growth rate: for much wider or longer panels the n p min(n, p) part "
        "dominates and the time of the spectrum rules grows in proportion to the larger side. "
        f"The last column is the number of factors the method returned (true k = {TRUE_K}), "
        "a check that the timed calls did real work.",
        "",
        _md(ex),
        "",
    ]
    if k_note:
        L += [k_note, ""]
    if fail_lines:
        L += ["## Cells that could not be run", "", *fail_lines, ""]
    flags = (" --quick" if args.quick else "") \
        + ("" if args.repeats == 5 else f" --repeats {args.repeats}") \
        + ("" if args.cell_budget == 60.0 else f" --cell-budget {args.cell_budget:g}")
    L += ["## Environment", "", _md(pd.DataFrame(env, columns=["item", "value"])), "",
          f"Reproduce: `python results/derived/scaling_benchmark.py results/derived{flags}`. "
          "Timings depend on the machine and on other load; the exponents are more "
          "portable than the absolute times.", ""]
    (outdir / "scaling.md").write_text("\n".join(L))


# palette: fixed categorical order (8 slots), text inks and recessive grid
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
         "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def _time_label(v: float) -> str:
    return f"{v * 1e3:g} ms" if v < 0.1 else f"{v:g} s"


# two sizes of the same figure: "slides" (11 in wide, legend on the right; scaling.png/.pdf) and
# "report" (5.5 in wide = one NeurIPS text column, legend below; scaling_report.pdf)
LAYOUTS = {
    "slides": {"files": ("scaling.png", "scaling.pdf"), "figsize": (11, 4.4), "font": 9.5,
               "title": 10.5, "legend": 9, "note": 8.5, "note_step": 0.07,
               "style": {"lw": 2, "ms": 7, "mec": "white", "mew": 0.9}, "grid_lw": 0.8,
               "spectrum_label": "the {k} spectrum rules (they overlap)", "below": False},
    "report": {"files": ("scaling_report.pdf",), "figsize": (5.5, 3.3), "font": 7.5,
               "title": 8, "legend": 7.5, "note": 7, "note_step": 0.06,
               "style": {"lw": 1.3, "ms": 4, "mec": "white", "mew": 0.5}, "grid_lw": 0.5,
               "spectrum_label": "{k} spectrum rules (overlap)", "below": True},
}


def plot(df: pd.DataFrame, outdir: Path) -> None:
    """Draw the figure in both sizes of ``LAYOUTS`` from the scaling.csv table."""
    for layout in LAYOUTS.values():
        _draw(df, outdir, layout)


def _draw(df: pd.DataFrame, outdir: Path, lay: dict) -> None:
    """Log-log time vs p (grid A) and time vs n (grid B) in one layout of ``LAYOUTS``.

    The eight spectrum rules take the same time to within a few per cent, so they are drawn
    as one line (median over the eight) with a band from the fastest to the slowest of them.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = df[df.status == "ok"]
    present = set(df.method)
    spectrum = [m for m in SPECTRUM_RULES if m in present]
    others = [m for m in ("parallel", "report", *BASELINES) if m in present]
    nA = int(df.loc[df.grid == "A", "n"].iloc[0])
    pB = int(df.loc[df.grid == "B", "p"].iloc[0])
    cols = [("A", "p", f"(a) n = {nA} observations, p grows",
             f"number of series p  (n = {nA})"),
            ("B", "n", f"(b) p = {pB} series, n grows",
             f"number of observations n  (p = {pB})")]
    rc = {"pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType, not Type 3
          "font.size": lay["font"], "axes.edgecolor": INK2, "axes.labelcolor": INK,
          "xtick.color": INK2, "ytick.color": INK2, "text.color": INK}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=lay["figsize"], sharey=True,
                                 constrained_layout=True)
        style = lay["style"]
        for ax, (grid, col, title, xlabel) in zip(axes, cols):
            g = ok[ok.grid == grid]
            s = (g[g.method.isin(spectrum)].groupby(col)["median_s"]
                 .agg(["median", "min", "max"]).reset_index())
            ax.fill_between(s[col], s["min"], s["max"], color=SLOTS[0], alpha=0.25, lw=0)
            ax.plot(s[col], s["median"], color=SLOTS[0], marker=MARKERS[0],
                    label=lay["spectrum_label"].format(k=len(spectrum)), **style)
            for c, m in enumerate(others, start=1):
                sm = g[g.method == m].sort_values(col)
                if sm.empty:
                    continue
                ax.plot(sm[col], sm["median_s"], color=SLOTS[c], marker=MARKERS[c],
                        ls="--" if m in BASELINES else "-", label=m, **style)
            failed = df[(df.grid == grid) & (df.status != "ok")].method.unique()
            for r, m in enumerate(failed):
                ax.annotate(f"{m}: no result where p > n",
                            xy=(0.98, 0.03 + lay["note_step"] * r), xycoords="axes fraction",
                            ha="right", va="bottom", fontsize=lay["note"], color=INK2)
            ax.set_xscale("log")
            ax.set_yscale("log")
            sizes = sorted(df[df.grid == grid][col].unique())
            ax.set_xticks(sizes, [str(v) for v in sizes])
            ax.minorticks_off()
            ax.grid(True, which="major", color=GRID, lw=lay["grid_lw"])
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc="left", fontsize=lay["title"], color=INK)
        lo, hi = ok["median_s"].min(), ok["median_s"].max()
        ticks = [10.0 ** e for e in range(int(np.floor(np.log10(lo))),
                                          int(np.ceil(np.log10(hi))) + 1)]
        axes[0].set_yticks(ticks, [_time_label(t) for t in ticks])
        axes[0].set_ylim(ticks[0], hi * 1.6)
        axes[0].minorticks_off()
        axes[0].set_ylabel("median time per call (log scale)")
        h, lab = axes[0].get_legend_handles_labels()
        if lay["below"]:
            fig.legend(h, lab, loc="outside lower center", ncol=3, frameon=False,
                       fontsize=lay["legend"], title="solid: kfactors; dashed: other libraries",
                       title_fontsize=lay["legend"], columnspacing=1.2, handlelength=2.6)
        else:
            axes[1].legend(h, lab, loc="center left", bbox_to_anchor=(1.02, 0.5),
                           frameon=False, fontsize=lay["legend"],
                           title="solid: kfactors\ndashed: other libraries",
                           title_fontsize=lay["legend"], alignment="left")
        for name in lay["files"]:
            if name.endswith(".png"):
                fig.savefig(outdir / name, dpi=200)
            else:  # no CreationDate, so a redraw from the same table gives the same file
                fig.savefig(outdir / name, metadata={"CreationDate": None})
        plt.close(fig)


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--quick", action="store_true", help="small smoke grid")
    ap.add_argument("--repeats", type=int, default=5, help="timed calls per cell (default 5)")
    ap.add_argument("--cell-budget", type=float, default=60.0,
                    help="seconds per slow cell (default 60)")
    ap.add_argument("--replot", action="store_true",
                    help="only redraw scaling.png/pdf and scaling_report.pdf from "
                    "<outdir>/scaling.csv (no timing)")
    args = ap.parse_args(argv)
    if args.replot:
        plot(pd.read_csv(args.outdir / "scaling.csv"), args.outdir)
        print(f"redrawn from {args.outdir}/scaling.csv -> scaling.{{png,pdf}}, "
              "scaling_report.pdf")
        return
    if args.repeats < 1:
        ap.error("--repeats must be >= 1")
    cfg = QUICK if args.quick else FULL
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    calls = method_calls()
    order = list(calls)
    report_sizes = set(cfg["report"])
    sizes = sorted({sz for g in ("A", "B") for sz in cfg[g]}, key=lambda t: (t[0] * t[1], t))
    cells: dict[tuple[str, int, int], dict] = {}
    load0 = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    t_all = time.perf_counter()
    for n, p in sizes:
        X = simulate(SimSpec(n=n, p=p, k=TRUE_K, regime="pervasive", noise="gauss"),
                     random_state=SEED).X
        for m, (kind, fn) in calls.items():
            if kind == "report" and (n, p) not in report_sizes:
                continue
            t0 = time.perf_counter()
            c = time_cell(fn, X, args.repeats, args.cell_budget)
            cells[(m, n, p)] = c
            med = f"{np.median(c['times']):.4f} s" if c["times"] else c["status"]
            print(f"{n:>5} x {p:<5} {m:<24} {med:>12}  ({len(c['times'])} calls, "
                  f"{time.perf_counter() - t0:.1f} s)", flush=True)
    wall = time.perf_counter() - t_all
    load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")

    rows = []
    for grid in ("A", "B"):
        for n, p in cfg[grid]:
            for m in order:
                c = cells.get((m, n, p))
                if c is None:
                    continue
                t = np.asarray(c["times"], dtype=float)
                rows.append({"method": m, "grid": grid, "n": n, "p": p,
                             "median_s": float(np.median(t)) if t.size else np.nan,
                             "min_s": float(t.min()) if t.size else np.nan,
                             "max_s": float(t.max()) if t.size else np.nan,
                             "repeats": int(t.size), "status": c["status"]})
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "scaling.csv", index=False, float_format="%.6g")

    env = environment()
    env.append(("1-minute load average", f"{load0:.2f} at start, {load1:.2f} at end"))
    write_markdown(df, cells, cfg, env, order, outdir, args, wall)
    plot(df, outdir)
    print(f"done in {wall:.1f} s -> {outdir}/scaling.{{csv,md,png,pdf}}, scaling_report.pdf")


if __name__ == "__main__":
    main()
