"""Metrics, statistics and figures from the result pickles in res/."""
import glob, pickle, os, re
from collections import defaultdict
import numpy as np
import sys
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from pymoo.indicators.hv import HV
from scipy.stats import mannwhitneyu

ALGOS = ["NSGA-II", "A-NSGA-II", "ACS", "A-ACS", "A-ACS-r0"]
KEY = {"NSGA-II": ("NSGA-II", "base"), "A-NSGA-II": ("A-NSGA-II", "base"), "ACS": ("ACS", "base"),
       "A-ACS": ("A-ACS", "base"), "A-ACS-r0": ("A-ACS", "r0_only")}
COL = {"NSGA-II": "#257de0", "A-NSGA-II": "#f47230", "ACS": "#00b894", "A-ACS": "#f2a600", "A-ACS-r0": "#ee7fac"}
MRK = {"NSGA-II": "o", "A-NSGA-II": "s", "ACS": "^", "A-ACS": "D", "A-ACS-r0": "v"}
EVALS = {"NSGA-II": 60, "A-NSGA-II": 60, "ACS": 30, "A-ACS": 30, "A-ACS-r0": 30}


HV_BOUNDS = {  # (ideal, nadir) per instance, frozen from the first 250 runs so new variants do not shift HV
    'L100': ([3790.096302, 818.681543], [4009.819348, 1010.044266]),
    'L200': ([4571.941662, 1383.051711], [4688.845, 1590.403684]),
    'DMM': ([14722.994732, 4876.718858], [15078.503313, 5085.126894]),
    'DMMEV': ([16475.454929, 5648.304349], [16686.876516, 5824.688478]),
}


def runs_of(R, inst, a):
    return R.get((inst,) + KEY[a], [])
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.5, "lines.linewidth": 1.5, "savefig.dpi": 300})


def load(res_dir="res"):
    R = defaultdict(list)          # (inst, algo, tag) -> list of runs
    for f in sorted(glob.glob(f"{res_dir}/*.pkl")):
        inst, algo, tag, seed = os.path.basename(f)[:-4].split("__")
        R[(inst, algo, tag)].append(pickle.load(open(f, "rb")))
    return R


def bounds(R, inst):
    """Normalisation bounds for HV (frozen for the reported instances)."""
    if inst in HV_BOUNDS:
        lo, hi = HV_BOUNDS[inst]
        return np.array(lo), np.array(hi)
    F = np.vstack([r["F"] for k, v in R.items() if k[0] == inst for r in v])
    return F.min(0), F.max(0)


def hv_of(F, ideal, nadir):
    return HV(ref_point=np.array([1.1, 1.1]))((F - ideal) / np.maximum(nadir - ideal, 1e-9))


def table(R, inst, tag="base"):
    ideal, nadir = bounds(R, inst)
    rows, hvs = [], {}
    for a in ALGOS:
        runs = runs_of(R, inst, a)
        if not runs:
            continue
        h = np.array([hv_of(r["F"], ideal, nadir) for r in runs]); hvs[a] = h
        rows.append(dict(algo=a, runs=len(runs), hv=h.mean(), hv_sd=h.std(),
                         npf=np.mean([len(r["F"]) for r in runs]),
                         z1=np.mean([r["F"][:, 0].min() for r in runs]), z1_sd=np.std([r["F"][:, 0].min() for r in runs]),
                         z2=np.mean([r["F"][:, 1].min() for r in runs]), z2_sd=np.std([r["F"][:, 1].min() for r in runs]),
                         t=np.mean([r["time"] for r in runs])))
    # pairwise Mann-Whitney U on HV: adaptive vs plain
    tests = {}
    for a, b in [("A-NSGA-II", "NSGA-II"), ("A-ACS", "ACS"), ("A-ACS-r0", "ACS"), ("NSGA-II", "ACS"), ("A-NSGA-II", "A-ACS-r0")]:
        if a in hvs and b in hvs:
            tests[(a, b)] = mannwhitneyu(hvs[a], hvs[b], alternative="two-sided").pvalue
    return rows, tests


def print_table(rows, tests, title=""):
    print(f"\n== {title}")
    print(f"{'algo':10s} {'runs':>4s} {'HV':>12s} {'|PF|':>5s} {'min Z1 (SAR)':>16s} {'min Z2 (kg)':>14s} {'time s':>7s}")
    for r in rows:
        print(f"{r['algo']:10s} {r['runs']:4d} {r['hv']:.3f}±{r['hv_sd']:.3f} {r['npf']:5.1f} "
              f"{r['z1']:9.0f}±{r['z1_sd']:5.0f} {r['z2']:8.0f}±{r['z2_sd']:4.0f} {r['t']:7.1f}")
    for (a, b), p in tests.items():
        print(f"   Mann-Whitney HV {a} vs {b}: p = {p:.3g}")


def fig_fronts(R, inst, ax, title):
    for a in ALGOS:
        runs = runs_of(R, inst, a)
        if not runs:
            continue
        allF = np.vstack([r["F"] for r in runs])
        from algos import pareto_filter
        P = pareto_filter(allF)
        P = P[np.argsort(P[:, 0])]
        ax.scatter(allF[:, 0], allF[:, 1], s=6, color=COL[a], alpha=0.25, marker=MRK[a], linewidths=0)
        ax.plot(P[:, 0], P[:, 1], color=COL[a], marker=MRK[a], ms=4, label=a, drawstyle="steps-post")
    ax.set_xlabel("Z1: operating cost (SAR/day)"); ax.set_ylabel("Z2: CO$_2$ (kg/day)")
    ax.set_title(title); ax.legend(frameon=False, fontsize=7)


def fig_convergence(R, inst, ax, title):
    ideal, nadir = bounds(R, inst)
    for a in ALGOS:
        runs = runs_of(R, inst, a)
        if not runs:
            continue
        curves = []
        for r in runs:
            H = r["hist"]
            step = max(1, len(H) // 40)
            xs = [(h[0] + 1) * EVALS[a] for h in H[::step]]
            curves.append([hv_of(h[5], ideal, nadir) for h in H[::step]])
        m = min(map(len, curves)); C = np.array([c[:m] for c in curves])
        ax.plot(xs[:m], C.mean(0), color=COL[a], label=a)
        ax.fill_between(xs[:m], C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=COL[a], alpha=0.15, lw=0)
    ax.set_xlabel("function evaluations"); ax.set_ylabel("hypervolume (normalised)")
    ax.set_title(title); ax.legend(frameon=False, fontsize=7)


def sweep(R, inst="L100"):
    ideal, nadir = bounds(R, inst)
    out = []
    for (i, a, tag), runs in sorted(R.items()):
        if i != inst:
            continue
        h = [hv_of(r["F"], ideal, nadir) for r in runs[:5]]
        out.append((a, tag, np.mean(h), np.std(h), np.mean([r["F"][:, 0].min() for r in runs]),
                    np.mean([r["F"][:, 1].min() for r in runs]), np.mean([r["time"] for r in runs])))
    return out


def fig_routes(inst, X, ax, title):
    from wcvrp import decode
    perm, th = X
    V = decode(inst, perm, th)
    S = inst.sites
    ax.scatter(inst.lng[S], inst.lat[S], s=4, color="#9c9c9c", zorder=2)
    cmap = plt.get_cmap("tab20")
    for k, r in enumerate(V):
        ax.plot(inst.lng[r], inst.lat[r], lw=0.8, color=cmap(k % 20), zorder=1)
    ax.scatter(inst.lng[inst.depots], inst.lat[inst.depots], marker="s", s=30, color="black", zorder=3, label="depot (assumed)")
    ax.scatter(inst.lng[inst.facs], inst.lat[inst.facs], marker="*", s=80, color="#c0392b", zorder=3, label="landfill")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title(title)
    ax.legend(frameon=False, fontsize=6, loc="lower left"); ax.set_aspect(1.1)


def pack(R, path="results/results.pkl.gz", keep_x=("DMM", "DMMEV")):
    """Store all runs in one compressed file (solutions kept only for the case study)."""
    import gzip
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {}
    for k, runs in R.items():
        out[k] = [dict(F=r["F"], time=r["time"], kw=r.get("kw"), hist=[h[:6] for h in r["hist"]],
                       X=r["X"] if k[0] in keep_x else None) for r in runs]
    with gzip.open(path, "wb") as f:
        pickle.dump(out, f, protocol=4)


def load_packed(path_or_url="results/results.pkl.gz"):
    import gzip, io, urllib.request
    if path_or_url.startswith("http"):
        with urllib.request.urlopen(path_or_url, timeout=120) as r:
            data = r.read()
        return defaultdict(list, pickle.load(gzip.GzipFile(fileobj=io.BytesIO(data))))
    with gzip.open(path_or_url, "rb") as f:
        return defaultdict(list, pickle.load(f))


# ---------------- Table V: vanilla vs. adaptive versions v1-v4 ----------------
VERSIONS = [
    ("NSGA-II", [("vanilla (fixed $p_m$, $\\theta$)", "NSGA-II", "base"),
                 ("v1: $p_m$ decay + 1/5 rule", "A-NSGA-II", "pm_only"),
                 ("v2: self-adaptive $\\sigma_\\theta$", "A-NSGA-II", "theta_only"),
                 ("v3: all rules (A-NSGA-II)", "A-NSGA-II", "base"),
                 ("v4: Q-learning (QL-NSGA-II)", "A-NSGA-II", "ql")]),
    ("ACS", [("vanilla (fixed $\\rho,\\beta,r_0$)", "ACS", "base"),
             ("v1: $\\rho(t)$ and $\\beta(t)$", "A-ACS", "time_only"),
             ("v2: $r_0$ trigger (A-ACS-r0)", "A-ACS", "r0_only"),
             ("v3: all rules (A-ACS)", "A-ACS", "base"),
             ("v4: Q-learning (QL-ACS)", "A-ACS", "ql")]),
]
INSTS = ["L100", "L200", "DMM"]


def version_table(R):
    """Returns {(family, label, inst): (mean HV, std HV, n runs, p vs vanilla)}."""
    out = {}
    for inst in INSTS:
        ideal, nadir = bounds(R, inst)
        for fam, rows in VERSIONS:
            base = None
            for i, (lab, algo, tag) in enumerate(rows):
                runs = R.get((inst, algo, tag), [])
                if not runs:
                    continue
                h = np.array([hv_of(r["F"], ideal, nadir) for r in runs])
                if i == 0:
                    base = h
                p = mannwhitneyu(h, base, alternative="two-sided").pvalue if i and base is not None else None
                out[(fam, lab, inst)] = (h.mean(), h.std(), len(h), p)
    return out


def print_version_table(T):
    for fam, rows in VERSIONS:
        print(f"\n{fam}")
        for lab, _, _ in rows:
            cells = []
            for inst in INSTS:
                v = T.get((fam, lab, inst))
                if v is None:
                    cells.append(f"{'-':>22s}")
                    continue
                m, s, n, p = v
                cells.append(f"{m:.3f}±{s:.3f} n={n:2d} " + (f"p={p:.3f}" if p is not None else "       "))
            print(f"  {lab[:34]:34s} " + " | ".join(cells))


# ---------------- Fig. 3: parameter trajectories ----------------
def traj(runs, evals_per_step, smooth=1):
    H = np.array([[h[3] for h in r["hist"]] for r in runs])
    m = H.mean(0)
    if smooth > 1:      # centred moving average, edges padded with the end values
        p = np.pad(m, smooth // 2, mode="edge")
        m = np.convolve(p, np.ones(smooth) / smooth, mode="valid")
    x = (np.arange(len(m)) + 1) * evals_per_step
    return x, m


def fig_adapt(R, inst="DMM", out=None):
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.35))
    a = ax[0]
    for algo, tag, lab, col, sm in [("NSGA-II", "base", "vanilla", "#257de0", 1),
                                    ("A-NSGA-II", "base", "rules (v3)", "#f47230", 1),
                                    ("A-NSGA-II", "ql", "Q-learning (v4)", "#7b3fb5", 9)]:
        runs = R.get((inst, algo, tag), [])
        if runs:
            x, m = traj(runs, 60, sm)
            a.plot(x, m, color=col, lw=1.1, label=lab)
    a.set_title("(a) NSGA-II: $p_m$", fontsize=7)
    a.set_xlabel("evaluations", fontsize=6)
    b = ax[1]
    for algo, tag, lab, col, sm in [("ACS", "base", "vanilla", "#00b894", 1),
                                    ("A-ACS", "r0_only", "trigger (v2)", "#ee7fac", 1),
                                    ("A-ACS", "ql", "Q-learning (v4)", "#7b3fb5", 9)]:
        runs = R.get((inst, algo, tag), [])
        if runs:
            x, m = traj(runs, 30, sm)
            b.plot(x, m, color=col, lw=1.1, label=lab)
    b.set_title("(b) ACS: $r_0$", fontsize=7)
    b.set_xlabel("evaluations", fontsize=6)
    for z in ax:
        z.tick_params(labelsize=5.5)
        z.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:g}k"))
    ax[0].legend(fontsize=5, frameon=False, loc="lower left")
    ax[1].legend(fontsize=5, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.7))
    fig.tight_layout(pad=0.3, w_pad=0.8)
    if out:
        fig.savefig(out, bbox_inches="tight")
    return fig
