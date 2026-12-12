"""Build the project notebook: every code cell is introduced by a markdown cell and commented line by line."""
import nbformat as nbf

REPO = "https://github.com/salma-alsalem/ISE571-Green-Waste-Routing"
RAW = "https://raw.githubusercontent.com/salma-alsalem/ISE571-Green-Waste-Routing/main/"
COLAB = ("https://colab.research.google.com/github/salma-alsalem/ISE571-Green-Waste-Routing/blob/main/"
         "ISE571_Group12_GreenWasteRouting.ipynb")
MAP = "https://salma-alsalem.github.io/ISE571-Green-Waste-Routing/maps/dammam_routes.html"
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------- title
md(f"""
# 🚛 Adaptive Bio-Inspired Optimization for Green Multi-Depot, Multi-Trip Waste Collection Routing
**ISE 571 Heuristic Search Methods · KFUPM · Term 261 · Final Course Project · Group 12**
Salma Alsalem and Haneen AlQaboos, Industrial and Systems Engineering Dept., KFUPM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}) &nbsp; [GitHub repository]({REPO}) &nbsp; [Interactive map]({MAP})

This notebook reproduces every table and figure of the paper. It solves a **bi-objective** waste collection routing problem:
- **Z1:** daily operating cost (SAR);
- **Z2:** load-dependent CO$_2$ emissions (kg).

The problem is a multi-depot, multi-trip, multi-disposal-facility capacitated VRP (M3CVRP). We compare **vanilla** (fixed-parameter) and **adaptive** versions of two bio-inspired algorithm families:

| Algorithm | Family (inspiration) | Version | Parameter control (course lectures L14 and L20) |
|---|---|---|---|
| NSGA-II | genetic algorithm (evolution) | vanilla | fixed $p_c$, $p_m$, $\\sigma_\\theta$ |
| A-NSGA-II | genetic algorithm (evolution) | adaptive | deterministic $p_m(t)$ + Rechenberg 1/5 success rule + self-adaptive $\\sigma_\\theta$ |
| ACS | ant colony system (ant foraging) | vanilla | fixed $\\rho$, $\\beta$, $r_0$ |
| A-ACS | ant colony system (ant foraging) | adaptive | exponential $\\rho(t)$ + linear $\\beta(t)$ + performance-triggered $r_0$ |
| A-ACS-r0 | ant colony system (ant foraging) | adaptive | performance-triggered $r_0$ only (kept after the ablation study) |
| QL-NSGA-II | genetic algorithm (evolution) | adaptive (v4) | **Q-learning** agent chooses $p_m$ each generation |
| QL-ACS | ant colony system (ant foraging) | adaptive (v4) | **Q-learning** agent chooses $r_0$ each iteration |

Section 9 compares every family as **vanilla, v1, v2, v3 (all hand-made rules) and v4 (Q-learning)**.
""")

md("""
## 📑 Contents
0. Setup
1. Benchmark data (Lan *et al.*, 2022)
2. Case study data (Dammam, Al-Khobar, Dhahran)
3. Model, objectives and decoder
4. Algorithms in pseudocode: vanilla vs. adaptive
5. Quick demo run
6. Full experiments (load or rerun)
7. Results table and statistical tests
8. Pareto fronts and convergence
9. **Vanilla vs. adaptive comparison**
10. Parameter study and ablation
11. Case study: routes and match-day scenario
12. Maps and animation
13. Summary of findings and reproducibility notes

## ⚙️ How to run
1. Click **Open in Colab** above, or run the notebook locally with Python 3.9 or newer.
2. Choose **Runtime → Run all**. The first cell installs `pymoo` and `folium` and clones the public repository. You need no account, key, upload or manual download.
3. All data come from public URLs:
   - the Lan *et al.* dataset, from its authors' GitHub;
   - the Dammam case instance, from this repository.
4. **`RERUN = False` (default):** the notebook loads the stored results of all 345 runs and rebuilds every table and figure in about a minute.
5. **`RERUN = True`:** the notebook reruns all experiments, which takes about 5–6 h on Colab. Every run is seeded, so you get the same numbers.
""")

# ---------------------------------------------------------------- 0 setup
md("""
## 0. Setup
This cell gets the code and the libraries ready:
- **The code:** the cell clones the public repository. If an older copy is already in the session, it updates that copy with `git pull` instead, so you always run the latest version.
- **The libraries:** it installs `pymoo`, which computes the hypervolume, and `folium`, which draws the interactive map.
- **The project modules:** it imports them:
  - `wcvrp` holds the model and the decoder;
  - `algos` holds the four algorithms;
  - `dammam` builds the case instance;
  - `analysis` computes the metrics and draws the figures;
  - `viz` draws the maps.
""")
code(f"""
# --- 0. Setup: get the latest code from the public repository and install the libraries ---
import os, sys, subprocess
REPO_URL = '{REPO}.git'
if os.path.exists('.git') and os.path.exists('wcvrp.py'):          # already inside a clone
    subprocess.run(['git', 'pull', '-q'], check=False)               # make sure it is the latest version
elif not os.path.exists('wcvrp.py'):                                 # fresh Colab session
    if not os.path.exists('ISE571-Green-Waste-Routing'):
        subprocess.run(['git', 'clone', '-q', REPO_URL], check=True)
    else:                                                            # an old clone from a previous run
        subprocess.run(['git', '-C', 'ISE571-Green-Waste-Routing', 'pull', '-q'], check=False)
    os.chdir('ISE571-Green-Waste-Routing')

# install the two libraries that Colab does not have by default
for pkg, mod in [('pymoo>=0.6', 'pymoo'), ('folium', 'folium')]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)

sys.path.insert(0, os.getcwd())
import numpy as np, matplotlib.pyplot as plt, pandas as pd
import wcvrp, algos, dammam, analysis                 # project modules (see the repository README)
from wcvrp import Instance, decode, evaluate, check, P
from algos import nsga2, acs

RERUN = False        # False = load the stored 345 runs (1 min); True = rerun every experiment (about 5-6 h)
print('ready, working directory:', os.getcwd())
""")

# ---------------------------------------------------------------- 1 data
md("""
## 1. Benchmark data: Lan *et al.* (2022) real-world dataset
The dataset has 3000 real waste collection sites, 3 depots and 3 disposal facilities. The cell downloads it **directly from the authors' public GitHub URL**. We then sample two instances with seed 1:
- **L100:** 100 sites;
- **L200:** 200 sites.

The published data have no road distances, so we use the great-circle distance × 1.3, a detour factor.

**Output:** the size of each instance, and the model parameters ($Q$, speed, shift length, unit costs, fuel rates).
""")
code("""
print('data URL:', wcvrp.LAN_URL)                     # public GitHub raw URL of the Lan et al. dataset
L100, L200 = Instance(100, seed=1), Instance(200, seed=1)   # sample 100 and 200 sites (seed 1)
for name, I in [('L100', L100), ('L200', L200)]:
    print(f"{name}: depots={I.D}, facilities={I.F}, sites={I.N}, total load={I.q.sum():,.0f} units, "
          f"service={I.s.sum()/3600:.1f} h, max site distance={I.dist[I.sites][:, I.sites].max():.0f} km")
# model parameters shared by both instance families (Table II of the paper)
pd.DataFrame({k: [v] for k, v in P.items()}, index=['value']).T
""")

md(f"""
## 2. Case study: Dammam, Al-Khobar and Dhahran (public data only)
The case instance is built from public sources only:

| What | Source |
|---|---|
| District boundaries | the open dataset *homaily/Saudi-Arabia-Regions-Cities-and-Districts* |
| Population | GASTAT census 2022 |
| Landfill location | Al Khaldi *et al.* (2021) |

200 container clusters are sampled inside the residential districts. The instance is stored in `data/dammam_case.csv` and loaded here from its **public URL**. Set `REGENERATE = True` to rebuild it from the district boundaries (a 61 MB download).

**Output:** the number of depots, facilities and sites; the total waste per day; and the first rows of the instance table.
""")
code(f"""
REGENERATE = False                                   # True = rebuild the instance from the raw district file
CASE_URL = '{RAW}data/dammam_case.csv'
if REGENERATE:
    rows = dammam.generate(200, seed=7)
else:
    try:
        rows = dammam.load_csv(CASE_URL)             # load from the public URL
    except Exception as e:                           # offline fallback: the copy in the cloned repository
        print('URL not reachable, using local copy:', e); rows = dammam.load_csv('data/dammam_case.csv')
DMM = dammam.to_instance(rows)                       # build distances, times and parameters
df = pd.DataFrame(rows)
print(df.kind.value_counts().to_dict(), '| sites per city:', df[df.kind=='site'].city.value_counts().to_dict())
print(f"total waste = {{DMM.q.sum()/1000:.1f}} t/day, truck payload Q = {{DMM.p['Q']/1000:.0f}} t, speed = {{DMM.p['speed']}} km/h")
df.head(6)
""")
md("""
The map below shows the case instance:
- **coloured points:** collection points, coloured by city;
- **black squares:** depots (assumed);
- **red star:** the Dammam landfill, the only disposal facility;
- **purple cross:** Aramco Stadium, used in the match-day scenario.
""")
code("""
fig, ax = plt.subplots(figsize=(5, 5))
for c, g in df[df.kind=='site'].groupby('city'):                    # one colour per city
    ax.scatter(g.lng, g.lat, s=8, label=c)
d = df[df.kind=='depot']; f = df[df.kind=='facility']
ax.scatter(d.lng, d.lat, marker='s', s=40, c='k', label='depot (assumed)')
ax.scatter(f.lng, f.lat, marker='*', s=150, c='red', label='landfill')
ax.scatter(*dammam.STADIUM[::-1], marker='P', s=80, c='purple', label='Aramco Stadium')
ax.set_xlabel('longitude'); ax.set_ylabel('latitude'); ax.legend(fontsize=7); ax.set_title('Dammam case instance'); plt.show()
""")

# ---------------------------------------------------------------- 3 model
md("""
## 3. Model, objectives and decoder
**Solution encoding.** A solution has two parts:
- a giant tour $\\pi$: a permutation of all sites;
- an unloading threshold $\\theta \\in [0.5, 1]$.

**Decoder.** The decoder turns a solution into a feasible plan:
1. Assign each site to its nearest depot, keeping the order of $\\pi$.
2. Add sites to the current truck. When the next site would make the load exceed $\\theta Q$, send the truck to the nearest facility to unload.
3. When the next site would break the 8-h shift, first scan the next 25 sites for one that still fits; if none fits, open a new truck.

**Objectives.**

$$Z_1 = \\sum_k f\\,z_k + \\sum_{k,(i,j)} \\big(c^d d_{ij} + c^t (t_{ij}+u_j)\\big)\\,x_{ijk} \\quad \\text{(SAR/day)}$$

$$Z_2 = \\gamma \\sum_{k,(i,j)} d_{ij}\\Big(\\rho_0\\, x_{ijk} + \\frac{\\rho_1-\\rho_0}{Q}\\, y_{ijk}\\Big) \\quad \\text{(kg CO}_2\\text{/day)}$$

Here $y_{ijk}$ is the load on arc $(i,j)$, so a truck that drives while full emits more.

**What the cell does.** It decodes one good tour with two thresholds and checks every constraint with `check()`:
- depots at the start and the end of each route;
- capacity;
- the 8-h shift;
- unloading before returning to the depot;
- every site visited once.

**Output:** with $\\theta = 0.8$, the truck makes more landfill trips, so the plan changes.
""")
code("""
rng = np.random.default_rng(0)
perm = wcvrp.two_opt(DMM, algos.nn_tour(DMM, 0, rng))    # a good tour: nearest neighbour + 2-opt
for theta in [1.0, 0.8]:                                   # unload when full vs. at 80 % of capacity
    V = decode(DMM, perm, theta)                           # giant tour -> list of truck routes
    check(DMM, V)                                          # raises an error if any constraint is broken
    z1, z2, st = evaluate(DMM, V)                          # Z1 (SAR), Z2 (kg CO2) and statistics
    trips = sum(sum(1 for n in r if n in DMM.facs) for r in V)
    print(f"theta={theta}: Z1={z1:,.0f} SAR, Z2={z2:,.0f} kg CO2, trucks={st['K']}, km={st['km']:.0f}, landfill trips={trips}")
""")

# ---------------------------------------------------------------- 4 pseudocode
md("""
## 4. Algorithms in pseudocode: vanilla vs. adaptive
Each family has one pseudocode below.
- **Vanilla version:** runs the plain lines, with fixed parameters.
- **Adaptive version:** also runs the lines marked **[adaptive]**, which change the parameters during the run.

Both families share:
- the same budget of 12,000 evaluations;
- the same decoder;
- an external Pareto archive $\\mathcal{A}$;
- a 2-opt memetic step, applied with probability 0.2.

### Algorithm 1: NSGA-II (vanilla) and A-NSGA-II (adaptive)
```
input: N = 60, T = 200, pc = 0.9, pm = 0.2, sigma_theta = 0.1
P <- 20 % randomized nearest-neighbour tours + 80 % random tours, theta ~ U(0.6, 1)
evaluate (Z1, Z2) of every (pi, theta) with the decoder;  A <- non-dominated of P
for t = 1..T:
    rank P by non-dominated sorting and crowding distance
    [adaptive] pm <- 0.5 * pm0 * (1 - 0.9 t/T) + 0.5 * pm            # deterministic control
    for each of N offspring:
        parents a, b <- binary tournament (rank, crowding)
        pi <- OX(a, b) with prob. pc;  inversion or swap with prob. pm
        [adaptive] sigma_theta <- sigma_theta * exp(0.3 N(0,1))      # self-adaptive control
        theta <- (theta_a + theta_b)/2 + N(0, sigma_theta^2);  2-opt on pi with prob. 0.2
    P <- best N of P + Q by rank, then crowding
    [adaptive] s <- share of offspring in the first front
    [adaptive] pm <- 1.2 pm if s > 1/5 else pm / 1.2                 # Rechenberg's 1/5 success rule
    A <- non-dominated of A + Q
return A
```

### Algorithm 2: multi-objective ACS (vanilla) and A-ACS (adaptive)
```
input: m = 30 ants, T = 400, alpha = 1, beta = 2, rho = 0.1, r0 = 0.9
tau1 (cost), tau2 (CO2) <- 1;  pheromone on five theta levels <- 1;  A <- empty
for t = 1..T:
    [adaptive] rho  <- 0.02 + 0.18 exp(-5 t/T)                       # exponential decay rho(t)
    [adaptive] beta <- beta0 (0.5 + t/T)                             # linear beta(t)
    for ant k = 1..m with weight lambda_k = k/(m-1):
        build pi: from site i go to the unvisited j with the largest
            w_ij = [tau1^(1-lambda) tau2^lambda]^alpha [eta1^(1-lambda) eta2^lambda]^beta
            with prob. r0, else sample j proportional to w_ij;  local update tau <- 0.9 tau + 0.1 tau0
        2-opt on pi with prob. 0.2;  draw theta by its pheromone;  evaluate (Z1, Z2)
    A <- non-dominated of A + ants
    evaporate all pheromone by rho;  each plan in A deposits rho * f_min / f on its arcs
    [adaptive] r0 <- r0 + 0.02 if best Z1 + Z2 improved else r0 - 0.02   # performance-triggered
return A
```
The ACS uses two heuristics:
- $\\eta^1 = 1/d$, which prefers short arcs;
- $\\eta^2 = \\eta^1 (1 + \\tilde q_j / d^F_j)$, which prefers heavy sites close to a facility, so the truck carries their load only a short way.

**A-ACS-r0** keeps only the last adaptive line.

### Algorithm 3: Q-learning parameter control (v4: QL-NSGA-II and QL-ACS)
The rules above are written by hand. Version v4 replaces them by a small Q-learning agent that *learns* which parameter value to use, in the same way as the adaptive GA with Q-learning shown in class.
```
input: actions pm in {0.05, 0.1, 0.2, 0.4, 0.6}   (ACS: r0 in {0.5, 0.7, 0.9, 0.98})
       alpha = 0.1 (learning rate), gamma = 0.9 (discount), epsilon = 0.2 (exploration)
Q(s, a) <- 0 for 8 states s = (stagnation 0, 1, 2, 3+) x (first / second half of the run)
for each generation of Algorithm 1 (iteration of Algorithm 2):
    a <- random action with prob. epsilon, else argmax_a Q(s, a);   pm (or r0) <- a
    run the vanilla lines once
    r  <- share of offspring (ants) that enter the first front (archive)      # reward
    s' <- (iterations since best Z1 + Z2 last improved, phase of the run)     # next state
    Q(s, a) <- Q(s, a) + alpha [ r + gamma max_a' Q(s', a') - Q(s, a) ];   s <- s'
```

**The versions we compare** (Section 9):

| Version | NSGA-II family | ACS family |
|---|---|---|
| vanilla | fixed $p_m$, $\\theta$ | fixed $\\rho$, $\\beta$, $r_0$ |
| v1 | $p_m$ decay + 1/5 rule | $\\rho(t)$ and $\\beta(t)$ |
| v2 | self-adaptive $\\sigma_\\theta$ | $r_0$ trigger (A-ACS-r0) |
| v3 | all rules (A-NSGA-II) | all rules (A-ACS) |
| v4 | Q-learning (QL-NSGA-II) | Q-learning (QL-ACS) |
""")

# ---------------------------------------------------------------- 5 demo
md("""
## 5. Quick demo: one short run of each algorithm (about 3 minutes)
This cell runs each algorithm once on L100, with a small budget, to show the code working before we load the full results. The `adaptive=True` flag switches on the [adaptive] lines of the pseudocode.

**Output:** for each algorithm,
- the number of Pareto plans found, $|PF|$;
- the cheapest cost found;
- the lowest CO$_2$ found;
- the run time.
""")
code("""
demo = {}
for name, fn, kw in [('NSGA-II',   nsga2, dict(pop=60, gens=40)),                   # vanilla GA
                     ('A-NSGA-II', nsga2, dict(pop=60, gens=40, adaptive=True)),    # adaptive GA
                     ('ACS',       acs,   dict(ants=30, iters=80)),                 # vanilla ant colony
                     ('A-ACS',     acs,   dict(ants=30, iters=80, adaptive=True)),   # adaptive ant colony
                     ('QL-NSGA-II', nsga2, dict(pop=60, gens=40, ql=True)),         # Q-learning controls pm
                     ('QL-ACS',    acs,   dict(ants=30, iters=80, ql=True))]:       # Q-learning controls r0
    r = fn(L100, seed=0, **kw); demo[name] = r                                      # r['F'] = Pareto front (Z1, Z2)
    print(f"{name:10s} |PF|={len(r['F']):2d}  min Z1={r['F'][:,0].min():7.0f}  min Z2={r['F'][:,1].min():6.0f}  time={r['time']:.0f}s")
""")

# ---------------------------------------------------------------- 6 experiments
md("""
## 6. Full experiments
**Budget.** Every run gets 12,000 objective evaluations:
- NSGA-II: 60 individuals × 200 generations;
- ACS: 30 ants × 400 iterations.

**Runs.**
- 10 independent runs (seeds 0–9) per algorithm on L100, L200 and DMM;
- 10 runs per instance for the Q-learning versions (v4);
- 5 runs per setting for the parameter study, the ablation, the single-rule versions (v1, v2) and the match-day scenario.

That gives 345 runs in total. With `RERUN = False`, the cell loads them from `results/results.pkl.gz`.
""")
code(f"""
if RERUN:   # rerun everything with the seeded runner, then store the results
    subprocess.run([sys.executable, 'exp.py', 'main', 'sweep', 'ablation', 'dmm', 'event', 'acsr0', 'v123', 'ql'], check=True)
    R = analysis.load('res'); analysis.pack(R)
else:       # load the stored runs (local copy, or the public URL if the file is missing)
    path = 'results/results.pkl.gz'
    R = analysis.load_packed(path if os.path.exists(path) else '{RAW}results/results.pkl.gz')
# R[(instance, algorithm, setting)] = list of runs; each run has its Pareto front F, solutions X and history
print(len(R), 'configurations,', sum(len(v) for v in R.values()), 'runs loaded')
""")

# ---------------------------------------------------------------- 7 results table
md("""
## 7. Results table and statistical tests (Table III of the paper)
**Metrics.**
- **HV (hypervolume):** the area dominated by the Pareto front, after normalising both objectives by the best and worst values found on the instance; the reference point is (1.1, 1.1). Higher is better: HV rewards both convergence and spread.
- **|PF|:** the number of non-dominated plans.
- **min Z1, min Z2:** the best cost and the best CO$_2$.
- **time:** the run time.

**Statistics.** Each cell shows the mean ± standard deviation over 10 runs. The p-values come from a two-sided Mann–Whitney U test on the 10 HV values of each algorithm.
""")
code("""
tables = {}
for inst in ['L100', 'L200', 'DMM']:
    rows_, tests = analysis.table(R, inst)          # mean/std of HV, |PF|, min Z1, min Z2, time + U tests
    analysis.print_table(rows_, tests, inst)
    tables[inst] = pd.DataFrame(rows_).set_index('algo').round(3)
""")
md("""
The runtimes above come from the experiment session, where up to four runs shared 2 cores. The paper reports runtimes that we re-measured with two runs in parallel (seed 0, `timing.py`):
""")
code("""
import json
t = pd.DataFrame(json.load(open('results/timing.json')), columns=['instance', 'algorithm', 'time_s'])
t.pivot(index='algorithm', columns='instance', values='time_s').round(0)      # seconds per run
""")

# ---------------------------------------------------------------- 8 fronts
md("""
## 8. Pareto fronts and convergence (Fig. 1 of the paper)
**How to read the plots.**
- **Top row:** each line is the best front of one algorithm, the union of its 10 runs. Lower-left is better on both objectives.
- **Bottom row:** the mean hypervolume against the number of evaluations, with a band of ± one standard deviation.

**What they show.** NSGA-II reaches most of its final quality within about 4,000 evaluations. ACS improves more slowly.
""")
code("""
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, inst in zip(axs, ['L100', 'L200', 'DMM']):
    analysis.fig_fronts(R, inst, ax, inst)          # attainment front of each algorithm
plt.tight_layout(); plt.show()
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, inst in zip(axs, ['L100', 'L200', 'DMM']):
    analysis.fig_convergence(R, inst, ax, inst)     # mean HV +/- std over the run
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------- 9 vanilla vs adaptive
md("""
## 9. Vanilla vs. adaptive versions (Table IV and Fig. 2 of the paper)
This section compares every adaptive version with its vanilla version, using the same instances, seeds and budget of 12,000 evaluations:
- **v1, v2:** one hand-made rule at a time;
- **v3:** all hand-made rules together (A-NSGA-II, A-ACS);
- **v4:** Q-learning chooses the parameter (Algorithm 3).

It has three parts:
1. **Table:** mean HV ± std of every version, and the Mann–Whitney p-value against the vanilla version. This is Table IV of the paper.
2. **Bar chart:** the same numbers as a picture.
3. **Parameter trajectories:** how each version moved its parameter during the run (Fig. 2 of the paper). The vanilla versions keep it flat.
""")
code("""
T5 = analysis.version_table(R)        # {(family, version, instance): (mean HV, std HV, runs, p vs vanilla)}
rows = [dict(family=f, version=v, instance=i, HV_mean=m, HV_std=s, runs=n, p_vs_vanilla=p)
        for (f, v, i), (m, s, n, p) in T5.items()]
va_table = pd.DataFrame(rows).pivot_table(index=['family', 'version'], columns='instance',
                                          values=['HV_mean', 'HV_std', 'p_vs_vanilla'], sort=False).round(3)
va_table
""")
code("""
# mean HV +/- std of every version, grouped by instance (vanilla = solid, adaptive = hatched)
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True)
for ax, (fam, rows_) in zip(axs, analysis.VERSIONS):
    w = 0.16
    for j, (lab, algo, tag) in enumerate(rows_):
        m = [T5.get((fam, lab, i), (np.nan,) * 4)[0] for i in analysis.INSTS]
        s = [T5.get((fam, lab, i), (np.nan,) * 4)[1] for i in analysis.INSTS]
        ax.bar(np.arange(3) + (j - 2) * w, m, w, yerr=s, capsize=2, label=lab.split(':')[0].split(' (')[0],
               color=plt.cm.viridis(j / 5), hatch=None if j == 0 else '//', edgecolor='white')
    ax.set_xticks(range(3)); ax.set_xticklabels(analysis.INSTS); ax.set_title(fam + ' family')
    ax.legend(ncol=5, fontsize=8, frameon=False)
axs[0].set_ylabel('hypervolume (higher is better)'); plt.tight_layout(); plt.show()
""")
code("""
# Fig. 2: how p_m (NSGA-II) and r0 (ACS) moved during the run on DMM, mean over the runs
analysis.fig_adapt(R, 'DMM'); plt.show()
""")
md("""
**What we learn.**
- **No version wins everywhere.** Six of the 24 differences from the vanilla versions are significant ($p<0.05$).
- **ACS family:** a rule helps where it pushes the colony towards exploration, which is what the parameter study (Section 10) asks for.
  - The $r_0$ trigger (v2) gains about **+27 % HV on L100** ($p<0.001$): it drops $r_0$ to its lower bound within about 1,000 evaluations.
  - $\\rho(t)$ with $\\beta(t)$ (v1) gains about **+27 % on L200** ($p=0.008$).
  - On DMM every adaptive ACS loses to vanilla: with one distant landfill, early exploitation of short arcs pays.
- **NSGA-II family:** no adaptive version changes the mean HV significantly, except a 6 % loss of v3 on L100, whose rules drive $p_m$ down to 0.03. The self-adaptive $\\sigma_\\theta$ (v2) is the best version on DMM. Every adaptive version about **halves the spread between runs** on L200 and DMM, so adaptation buys reliability.
- **Q-learning (v4):** it needs no hand-made rule. It learns to keep $p_m$ near 0.15 (best mean on L100) and $r_0$ near 0.6, the region the parameter study favours. With only 200–400 decisions per run it matches the vanilla versions on the Lan data, but it does not beat the best hand-made rule and loses on DMM.
""")

# ---------------------------------------------------------------- 10 sweep
md("""
## 10. Parameter study and ablation of the adaptive rules (L100, 5 runs each; summarised in the "Effect of the parameters" paragraph of the paper)
**Parameter study.** One parameter at a time is changed around its default:
- NSGA-II: $p_m$, $p_c$ and the population size;
- ACS: $\\rho$, $r_0$, $\\beta$ and the number of ants.

**Ablation.** Each adaptive rule is switched on alone, to see which rule helps.

**How to read the table.** A higher HV means a better setting. NSGA-II barely changes (HV 0.85–0.93), while ACS is very sensitive (HV 0.39–0.68).
""")
code("""
sw = pd.DataFrame(analysis.sweep(R, 'L100'), columns=['algo', 'setting', 'HV', 'HV_sd', 'min_Z1', 'min_Z2', 'time_s']).round(3)
sw.sort_values(['algo', 'HV'], ascending=[True, False])       # best setting of each algorithm on top
""")

# ---------------------------------------------------------------- 11 case study
md("""
## 11. Case study: routes (Fig. 3 of the paper) and the match-day scenario
From all Dammam runs we take two plans:
- the **cheapest** plan (lowest $Z_1$);
- the **greenest** plan (lowest $Z_2$).

**How to read the maps.**
- Each colour is one truck.
- The long straight lines to the red star are trips to the landfill.

**What they show.** The greenest plan drives *more* kilometres but emits *less* CO$_2$, because it makes one extra landfill trip and so drives the long haul with a lighter load.
""")
code("""
from algos import pareto_filter
dmm_runs = [r for k, v in R.items() if k[0] == 'DMM' for r in v]            # all algorithms, all runs
allF = np.vstack([r['F'] for r in dmm_runs]); allX = [x for r in dmm_runs for x in r['X']]
iF = np.argmin(allF[:, 0]); iE = np.argmin(allF[:, 1])                       # cheapest and greenest plans
fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, i, t in [(axs[0], iF, 'cheapest plan'), (axs[1], iE, 'greenest plan')]:
    analysis.fig_routes(DMM, allX[i], ax, f"{t}: Z1={allF[i,0]:,.0f} SAR, Z2={allF[i,1]:,.0f} kg")
plt.tight_layout(); plt.show()
for i, t in [(iF, 'cheapest'), (iE, 'greenest')]:
    perm, th = allX[i]; V = decode(DMM, perm, th); z1, z2, st = evaluate(DMM, V)
    print(f"{t}: theta={th:.2f}, trucks={st['K']}, km={st['km']:.0f}, crew h={st['hours']:.1f}, "
          f"landfill trips={sum(sum(1 for n in r if n in DMM.facs) for r in V)}")
""")
md("""
**Match-day scenario (AFC Asian Cup 2027, Aramco Stadium).**
- The stadium adds 47,000 fans × 0.44 kg = 20.7 t of waste, at four stadium nodes.
- Sites within 3 km of the stadium get 30 % more waste.

The cell compares the best cost and the best CO$_2$ on a normal day and on a match day.
""")
code("""
EV = dammam.load_event()                                                     # match-day instance
print(f"match day: {EV.N} sites, total waste {EV.q.sum()/1000:.1f} t (normal day {DMM.q.sum()/1000:.1f} t)")
for a in ['A-NSGA-II', 'ACS']:
    for inst in ['DMM', 'DMMEV']:
        runs = R[(inst, a, 'base')][:5]                                      # 5 runs each
        print(f"{a:10s} {inst:6s} min Z1 = {np.mean([r['F'][:,0].min() for r in runs]):8.0f} SAR   "
              f"min Z2 = {np.mean([r['F'][:,1].min() for r in runs]):6.0f} kg")
""")

# ---------------------------------------------------------------- 12 maps
md(f"""
## 12. Maps and animation
The notebook shows the plans in three ways:
- **Static maps:** the background shows the real district boundaries of the three cities.
- **Animation:** one simulated working day of the cheapest plan. Each truck marker turns from green (empty) to red (full) and resets at the landfill; this is the load effect behind $Z_2$.
- **Interactive map:**
  - zoom into the streets;
  - switch between the cheapest, greenest and match-day plans;
  - click any collection point.

  The moving dashes show the driving direction. It is also online at [{MAP}]({MAP}).
""")
code("""
import viz
from IPython.display import Image, display
def best_plan(key, obj):
    # best plan for objective obj (0 = cost, 1 = CO2) over all runs on an instance
    runs = [r for k, v in R.items() if k[0] == key for r in v]
    F = np.vstack([r['F'] for r in runs]); X = [x for r in runs for x in r['X']]
    return X[int(np.argmin(F[:, obj]))]
cheap, green, ev_cheap = best_plan('DMM', 0), best_plan('DMM', 1), best_plan('DMMEV', 0)
fig, axs = plt.subplots(1, 2, figsize=(12, 6))
viz.static_map(DMM, cheap, axs[0], 'Cheapest plan (normal day)')
viz.static_map(EV, ev_cheap, axs[1], 'Cheapest plan (AFC Asian Cup match day)', show_stadium=True)
axs[0].legend(loc='lower left', fontsize=7); plt.tight_layout(); plt.show()
""")
code("""
MAKE_GIF = False      # True = rebuild the animation (about 1 minute); otherwise show the stored one
if MAKE_GIF:
    viz.animate(DMM, cheap, 'figs/trucks_day.gif')
display(Image(filename='figs/trucks_day.gif'))
""")
code("""
# interactive map (Esri street tiles; switch plans and backgrounds in the layer box at the top right)
m = viz.folium_map(DMM, {'Cheapest plan': (DMM, cheap), 'Greenest plan': (DMM, green), 'Match-day plan': (EV, ev_cheap)},
                   'maps/dammam_routes.html')
m
""")

# ---------------------------------------------------------------- 13 summary
md("""
## 13. Summary of findings
1. **NSGA-II vs. ACS:** the NSGA-II family beats the ACS family on all three instances. Its hypervolume is 1.8–2.4× higher, its fronts hold about twice as many plans, and it is 1.4–2.6× faster for the same budget.
2. **Vanilla vs. adaptive (v1–v4):** adaptation helps when it pushes the search the way the problem needs.
   - The $r_0$ trigger improves ACS by about 27 % on L100, and $\\rho(t)$ with $\\beta(t)$ by about 27 % on L200.
   - Every adaptive NSGA-II about halves the run-to-run spread on L200 and DMM.
   - Q-learning learns sensible parameter values without a hand-made rule and matches the vanilla versions on the Lan data.
3. **Cost vs. CO$_2$:** on the Lan data, a 1.4 % higher cost cuts CO$_2$ by 7.6 %. In Dammam, the long haul to a single landfill leaves a narrow trade-off.
4. **Match day:** an Asian Cup match adds about 11 % to the cost and 16 % to the CO$_2$, plus one truck and four extra landfill trips.

## Reproducibility notes
**Code files:**

| File | Content |
|---|---|
| `wcvrp.py` | instance, decoder, objectives, 2-opt |
| `algos.py` | NSGA-II, ACS and their adaptive versions, including Q-learning control |
| `dammam.py` | case instance |
| `exp.py` | experiment runner |
| `analysis.py` | metrics, Table IV (versions v1–v4) and figures |
| `viz.py` | maps |

**Seeds:** every run is seeded with `numpy.random.default_rng(seed)`. Runtimes depend on the machine.

**Private data:** the municipality operational plans used to check the case-study assumptions are internal and are **not** included here. This notebook uses only public data.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
nbf.write(nb, "ISE571_Group12_GreenWasteRouting.ipynb")
print("written", len(C), "cells:", sum(c.cell_type == 'markdown' for c in C), "markdown,", sum(c.cell_type == 'code' for c in C), "code")
