"""NSGA-II and multi-objective ACS (plain and adaptive) for the green M3CVRP."""
import time
import numpy as np
from wcvrp import decode, evaluate, two_opt


# ---------------- Pareto utilities ----------------
def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def nondominated_sort(F):
    n = len(F)
    S = [[] for _ in range(n)]
    cnt = np.zeros(n, int)
    fronts = [[]]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(F[i], F[j]):
                S[i].append(j)
            elif dominates(F[j], F[i]):
                cnt[i] += 1
        if cnt[i] == 0:
            fronts[0].append(i)
    k = 0
    while fronts[k]:
        nxt = []
        for i in fronts[k]:
            for j in S[i]:
                cnt[j] -= 1
                if cnt[j] == 0:
                    nxt.append(j)
        k += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding(F):
    n, m = F.shape
    cd = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        o = np.argsort(F[:, k])
        cd[o[0]] = cd[o[-1]] = np.inf
        rng = F[o[-1], k] - F[o[0], k] or 1.0
        cd[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / rng
    return cd


def pareto_filter(F, X=None):
    F = np.asarray(F)
    keep = [i for i in range(len(F)) if not any(dominates(F[j], F[i]) for j in range(len(F)) if j != i)]
    # drop duplicates
    _, u = np.unique(np.round(F[keep], 6), axis=0, return_index=True)
    keep = [keep[i] for i in sorted(u)]
    return (F[keep], [X[i] for i in keep]) if X is not None else F[keep]


# ---------------- permutation operators ----------------
def ox(p1, p2, rng):
    n = len(p1)
    a, b = sorted(rng.choice(n, 2, replace=False))
    child = -np.ones(n, int)
    child[a:b] = p1[a:b]
    used = set(p1[a:b].tolist())
    fill = [g for g in p2 if g not in used]
    child[np.r_[0:a, b:n]] = fill
    return child


def mutate(perm, rng):
    c = perm.copy()
    i, j = sorted(rng.choice(len(c), 2, replace=False))
    if rng.random() < 0.5:
        c[i:j + 1] = c[i:j + 1][::-1]          # inversion
    else:
        c[i], c[j] = c[j], c[i]                # swap
    return c


def objectives(inst, perm, theta=1.0):
    z1, z2, _ = evaluate(inst, decode(inst, perm, theta))
    return np.array([z1, z2])


def nn_tour(inst, start, rng=None, noise=0.0):
    """Nearest-neighbour giant tour (optionally randomised) used to seed the population."""
    S = inst.sites
    D = inst.dist[np.ix_(S, S)]
    N = len(S)
    unv = np.ones(N, bool); cur = start; tour = [cur]; unv[cur] = False
    while unv.any():
        cand = np.where(unv)[0]
        d = D[cur, cand] * (1 + noise * rng.random(len(cand))) if noise else D[cur, cand]
        cur = cand[np.argmin(d)]; tour.append(cur); unv[cur] = False
    return np.array(tour)


# ---------------- NSGA-II (plain / adaptive) ----------------
def nsga2(inst, pop=60, gens=150, pc=0.9, pm=0.2, adaptive=False, seed=0,
          seed_frac=0.2, log=False, time_limit=None, adapt_pm=None, adapt_theta=None, ls=0.2,
          ql=False, ql_alpha=0.1, ql_gamma=0.9, ql_eps=0.2):
    """adaptive=True uses the two parameter-control schemes of Lecture 14:
    (i) deterministic decay of the mutation rate, pm(t) = pm0 * (1 - 0.9 t/T), and
    (ii) feedback (1/5 success rule): if more than 1/5 of the offspring enter the
    first front, the mutation rate is increased, otherwise it is decreased."""
    adapt_pm = adaptive if adapt_pm is None else adapt_pm
    adapt_theta = adaptive if adapt_theta is None else adapt_theta
    rng = np.random.default_rng(seed)
    N = inst.N
    n_seed = int(seed_frac * pop)
    P = [nn_tour(inst, rng.integers(N), rng, noise=0.3) for _ in range(n_seed)]
    P += [rng.permutation(N) for _ in range(pop - n_seed)]
    TH = list(rng.uniform(0.6, 1.0, pop))       # unloading threshold gene
    SG = [0.1] * pop                            # self-adaptive step size of theta
    F = np.array([objectives(inst, x, th) for x, th in zip(P, TH)])
    pm_t, hist = pm, []
    archF, archX = pareto_filter(F, list(zip(P, TH)))
    if ql:   # Q-learning parameter control: actions = mutation-rate levels
        QA = np.array([0.05, 0.1, 0.2, 0.4, 0.6]); QT = np.zeros((8, len(QA)))
        stag, best_sum, state = 0, archF[:, 0].min() + archF[:, 1].min(), 0
    t0 = time.time()
    for g in range(gens):
        if ql:
            act = rng.integers(len(QA)) if rng.random() < ql_eps else int(np.argmax(QT[state]))
            pm_t = float(QA[act])
        fronts = nondominated_sort(F)
        rank = np.empty(len(P), int)
        cd = np.empty(len(P))
        for r, fr in enumerate(fronts):
            rank[fr] = r
            cd[fr] = crowding(F[fr])

        def tour():
            i, j = rng.choice(len(P), 2, replace=False)
            if rank[i] != rank[j]:
                return i if rank[i] < rank[j] else j
            return i if cd[i] > cd[j] else j
        if adapt_pm:
            pm_det = pm * (1 - 0.9 * g / gens)                  # deterministic
            pm_t = float(np.clip(0.5 * pm_det + 0.5 * pm_t, 0.01, 0.9))
        Q, QTH, QSG = [], [], []
        while len(Q) < pop:
            ia, ib = tour(), tour()
            a, b = P[ia], P[ib]
            c = ox(a, b, rng) if rng.random() < pc else a.copy()
            if rng.random() < pm_t:
                c = mutate(c, rng)
            sg, th = (SG[ia] + SG[ib]) / 2, (TH[ia] + TH[ib]) / 2
            if adapt_theta:   # self-adaptive Gaussian step on theta (L14)
                sg = float(np.clip(sg * np.exp(0.3 * rng.normal()), 0.01, 0.3))
            th = float(np.clip(th + rng.normal(0, sg), 0.5, 1.0))
            if rng.random() < ls:
                c = two_opt(inst, c)
            Q.append(c); QTH.append(th); QSG.append(sg)
        FQ = np.array([objectives(inst, x, th) for x, th in zip(Q, QTH)])
        R, FR = P + Q, np.vstack([F, FQ])
        RTH, RSG = TH + QTH, SG + QSG
        fronts = nondominated_sort(FR)
        new = []
        for fr in fronts:
            if len(new) + len(fr) <= pop:
                new += fr
            else:
                c = crowding(FR[fr])
                new += [fr[i] for i in np.argsort(-c)[:pop - len(new)]]
                break
        if adapt_pm:                                            # 1/5 success rule
            success = sum(i >= pop for i in fronts[0]) / pop      # share of offspring that are non-dominated
            pm_t = min(0.9, pm_t * 1.2) if success > 0.2 else max(0.01, pm_t / 1.2)
        archF, archX = pareto_filter(np.vstack([archF, FQ]), archX + list(zip(Q, QTH)))
        if ql:   # reward = share of offspring in the first front; state = (stagnation bin, phase)
            reward = sum(i >= pop for i in fronts[0]) / pop
            cur = archF[:, 0].min() + archF[:, 1].min()
            stag = 0 if cur < best_sum - 1e-9 else stag + 1; best_sum = min(best_sum, cur)
            nstate = min(stag, 3) * 2 + (g >= gens // 2)
            QT[state, act] += ql_alpha * (reward + ql_gamma * QT[nstate].max() - QT[state, act])
            state = nstate
        P, F = [R[i] for i in new], FR[new]
        TH, SG = [RTH[i] for i in new], [RSG[i] for i in new]
        hist.append((g, archF[:, 0].min(), archF[:, 1].min(), pm_t, time.time() - t0, archF.copy()))
        if time_limit and time.time() - t0 > time_limit:
            break
    return dict(F=archF, X=archX, hist=hist, time=time.time() - t0)


# ---------------- multi-objective ACS (plain / adaptive) ----------------
def acs(inst, ants=30, iters=150, alpha=1.0, beta=2.0, rho=0.1, r0=0.9, xi=0.1, adaptive=False, ls=0.2,
        seed=0, log=False, time_limit=None, adapt_rho=None, adapt_beta=None, adapt_r0=None,
        beta_range=(0.5, 1.5), ql=False, ql_alpha=0.1, ql_gamma=0.9, ql_eps=0.2):
    """Multi-objective Ant Colony System building giant-tour permutations.
    Two pheromone matrices (cost, CO2); each ant k uses a weight lam_k in [0,1] to
    mix them (Iredi et al.). Heuristic: 1/distance for cost and 1/(distance*load
    factor) favouring heavy sites near facilities for CO2.  Archive = Pareto set.
    adaptive=True uses the schemes of Lecture 20: exponential decay of rho,
    linear increase of beta, and performance-triggered r0."""
    rng = np.random.default_rng(seed)
    N = inst.N
    S = inst.sites
    Dm = inst.dist[np.ix_(S, S)] + 1e-3
    eta1 = 1.0 / Dm
    fdist = inst.dist[S][:, inst.facs].min(1) + 1e-3                # site -> nearest facility
    qn = inst.q[S] / inst.q[S].max()
    eta2 = eta1 * (1.0 + qn[None, :] / fdist[None, :])               # heavy & close to facility
    tau0 = 1.0
    T1 = np.full((N + 1, N), tau0)   # row N = virtual start
    T2 = np.full((N + 1, N), tau0)
    LV = np.array([0.6, 0.7, 0.8, 0.9, 1.0])       # unloading-threshold levels
    TL = np.ones(len(LV))                            # pheromone on theta levels
    archF, archX = np.empty((0, 2)), []
    adapt_rho = adaptive if adapt_rho is None else adapt_rho
    adapt_beta = adaptive if adapt_beta is None else adapt_beta
    adapt_r0 = adaptive if adapt_r0 is None else adapt_r0
    rho_t, beta_t, r0_t = rho, beta, r0
    best_prev, hist = np.inf, []
    if ql:   # Q-learning parameter control: actions = exploitation-rate (r0) levels
        QA = np.array([0.5, 0.7, 0.9, 0.98]); QT = np.zeros((8, len(QA)))
        stag, best_sum, state = 0, np.inf, 0
    t0 = time.time()
    for it in range(iters):
        if ql:
            act = rng.integers(len(QA)) if rng.random() < ql_eps else int(np.argmax(QT[state]))
            r0_t = float(QA[act])
        if adapt_rho:                                    # rho(t) = rho_min + (rho_max - rho_min) e^(-lambda t)
            rho_t = 0.02 + (0.2 - 0.02) * np.exp(-5 * it / iters)
        if adapt_beta:                                   # beta(t) = b_start + (b_end - b_start) t / T
            b0, b1 = beta * beta_range[0], beta * beta_range[1]
            beta_t = b0 + (b1 - b0) * it / iters
        sols, Fs = [], []
        for k in range(ants):
            lam = k / max(ants - 1, 1)
            unv = np.ones(N, bool)
            cur = rng.integers(N)                         # random first site
            perm = [cur]; unv[cur] = False
            while unv.any():
                cand = np.where(unv)[0]
                tau = (T1[cur, cand] ** (1 - lam)) * (T2[cur, cand] ** lam)
                eta = (eta1[cur, cand] ** (1 - lam)) * (eta2[cur, cand] ** lam)
                w = tau ** alpha * eta ** beta_t
                if rng.random() <= r0_t:
                    nxt = cand[np.argmax(w)]
                else:
                    nxt = rng.choice(cand, p=w / w.sum())
                # local pheromone update (ACS)
                T1[cur, nxt] = (1 - xi) * T1[cur, nxt] + xi * tau0
                T2[cur, nxt] = (1 - xi) * T2[cur, nxt] + xi * tau0
                perm.append(nxt); unv[nxt] = False; cur = nxt
            perm = np.array(perm)
            if rng.random() < ls:
                perm = two_opt(inst, perm)
            li = rng.choice(len(LV), p=TL / TL.sum())
            sols.append((perm, LV[li])); Fs.append(objectives(inst, perm, LV[li]))
        Fs = np.array(Fs)
        archF, archX = pareto_filter(np.vstack([archF, Fs]), archX + sols)
        # global update: archive solutions reinforce both matrices
        T1 *= (1 - rho_t); T2 *= (1 - rho_t); TL *= (1 - rho_t)
        f1min, f2min = archF[:, 0].min(), archF[:, 1].min()
        for f, (x, th) in zip(archF, archX):
            d1, d2 = rho_t * f1min / f[0], rho_t * f2min / f[1]
            T1[x[:-1], x[1:]] += d1; T2[x[:-1], x[1:]] += d2
            TL[np.argmin(abs(LV - th))] += (d1 + d2) / 2
        TL = np.clip(TL, 0.05, None)
        T1 = np.clip(T1, 1e-3, 10); T2 = np.clip(T2, 1e-3, 10)
        if adapt_r0:                                     # performance-triggered r0
            score = f1min + f2min
            r0_t = min(0.98, r0_t + 0.02) if score < best_prev - 1e-9 else max(0.5, r0_t - 0.02)
            best_prev = min(best_prev, score)
        if ql:   # reward = share of this iteration's ants that entered the archive
            inA = sum(any(np.allclose(f, a) for a in archF) for f in Fs)
            reward = inA / ants
            cur = f1min + f2min
            stag = 0 if cur < best_sum - 1e-9 else stag + 1; best_sum = min(best_sum, cur)
            nstate = min(stag, 3) * 2 + (it >= iters // 2)
            QT[state, act] += ql_alpha * (reward + ql_gamma * QT[nstate].max() - QT[state, act])
            state = nstate
        hist.append((it, f1min, f2min, r0_t, time.time() - t0, archF.copy()))
        if time_limit and time.time() - t0 > time_limit:
            break
    return dict(F=archF, X=archX, hist=hist, time=time.time() - t0)
