"""Green bi-objective M3CVRP: instance, decoder, objectives."""
import json, math, urllib.request
import numpy as np

LAN_URL = "https://raw.githubusercontent.com/Joe12138/Large-Scale-WCP-Dataset-For-M3CVRP/main/"

# ---------------- parameters (sources in the paper) ----------------
P = dict(
    Q=72000.0,          # vehicle capacity, units (Lan et al.)
    speed=45.0,         # km/h (Lan et al.)
    WT=8.0 * 3600,      # max working time, s (Lan et al.)
    detour=1.3,         # road / great-circle distance factor (assumption)
    unload=900.0,       # unloading time at a disposal facility, s (assumption, 15 min)
    f=600.0,            # fixed daily cost per truck, SAR (assumption)
    c_d=1.2,            # distance cost, SAR/km (fuel + maintenance, assumption)
    c_t=60.0,           # driver+crew cost, SAR/h (assumption)
    rho0=0.57,          # fuel use empty, L/km (57 L/100 km)
    rho1=1.41,          # fuel use full,  L/km (141 L/100 km)
    gamma=2.32,         # kg CO2 per L diesel (Khalid et al.)
)


def _get(name, local_dir=None):
    if local_dir:
        return json.load(open(f"{local_dir}/{name}"))
    with urllib.request.urlopen(LAN_URL + name, timeout=60) as r:
        return json.loads(r.read().decode())


def haversine(lat1, lng1, lat2, lng2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lng2 - lng1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


class Instance:
    """Nodes: 0..D-1 depots, D..D+F-1 facilities, D+F.. sites."""

    def __init__(self, n_sites=200, seed=0, local_dir=None, params=None):
        self.p = dict(P, **(params or {}))
        dep = _get("Depots.json", local_dir)["depot"]
        fac = _get("DisposalFacilities.json", local_dir)["disposal_facility"]
        pts = _get("WasteCollectionSites.json", local_dir)["point"]
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pts), size=min(n_sites, len(pts)), replace=False)
        pts = [pts[i] for i in sorted(idx)]
        allp = dep + fac + pts
        self._build(len(dep), len(fac),
                    np.array([q["lat"] / 1e6 for q in allp]), np.array([q["lng"] / 1e6 for q in allp]),
                    np.array([0.0] * (len(dep) + len(fac)) + [float(q["capacity"]) for q in pts]),
                    np.array([0.0] * (len(dep) + len(fac)) + [float(q["stopLength"]) for q in pts]))

    @classmethod
    def from_table(cls, kind, lat, lng, q, s, params=None):
        """Build an instance from a node table; kind is 'depot', 'facility' or 'site'
        and rows must be ordered depots, facilities, sites."""
        self = cls.__new__(cls)
        self.p = dict(P, **(params or {}))
        kind = list(kind)
        self._build(kind.count("depot"), kind.count("facility"), np.asarray(lat, float),
                    np.asarray(lng, float), np.asarray(q, float), np.asarray(s, float))
        return self

    def _build(self, D, F, lat, lng, q, s):
        self.D, self.F, self.N = D, F, len(lat) - D - F
        self.lat, self.lng, self.q, self.s = lat, lng, q, s
        n = len(lat)
        self.dist = self.p["detour"] * haversine(self.lat[:, None], self.lng[:, None],
                                                 self.lat[None, :], self.lng[None, :])
        self.time = self.dist / self.p["speed"] * 3600.0
        self.depots = np.arange(self.D)
        self.facs = np.arange(self.D, self.D + self.F)
        self.sites = np.arange(self.D + self.F, n)
        # nearest facility from every node, and nearest depot of every site
        self.near_fac = self.facs[np.argmin(self.dist[:, self.facs], axis=1)]
        self.home = self.depots[np.argmin(self.dist[:, self.depots], axis=1)]


def decode(inst, perm, theta=1.0, window=25):
    """Giant-tour decoder.
    perm : order of site indices (0..N-1). Sites are served by the depot nearest
    to them; within a depot the permutation order is kept. A truck unloads at the
    nearest facility when the next site would exceed theta*Q, and a new truck starts
    when the working time would be exceeded. Returns list of vehicles; each vehicle
    is a list of node sequences (trips)."""
    p = inst.p
    Q, WT = theta * p["Q"], p["WT"]
    sites = inst.sites[np.asarray(perm)]
    vehicles = []
    for d in inst.depots:
        seq = [c for c in sites if inst.home[c] == d]
        i = 0
        while i < len(seq):
            route, cur, t, load = [d], d, 0.0, 0.0
            while i < len(seq):
                c = seq[i]
                f_after = inst.near_fac[c]
                t_c = t + inst.time[cur, c] + inst.s[c]
                fits_load = load + inst.q[c] <= Q
                # time needed if we take c, then unload and go home
                t_close = t_c + inst.time[c, f_after] + p["unload"] + inst.time[f_after, d]
                if fits_load and t_close <= WT:
                    route.append(c); t, cur, load = t_c, c, load + inst.q[c]; i += 1
                    continue
                if not fits_load and load > 0:
                    # unload, then check the next site still fits in the shift
                    f = inst.near_fac[cur]
                    t_f = t + inst.time[cur, f] + p["unload"]
                    t_try = t_f + inst.time[f, c] + inst.s[c] + inst.time[c, inst.near_fac[c]] \
                        + p["unload"] + inst.time[inst.near_fac[c], d]
                    if t_try <= WT:
                        route.append(f); t, cur, load = t_f, f, 0.0
                        continue
                # look-ahead fill: before closing, serve the first of the next
                # `window` sites that still fits in this shift (keeps fleet small)
                moved = False
                for j in range(i + 1, min(i + 1 + window, len(seq))):
                    c2 = seq[j]
                    t2 = t + inst.time[cur, c2] + inst.s[c2]
                    if load + inst.q[c2] <= Q and t2 + inst.time[c2, inst.near_fac[c2]] + p["unload"] \
                            + inst.time[inst.near_fac[c2], d] <= WT:
                        seq.insert(i, seq.pop(j)); moved = True
                        break
                if moved:
                    continue
                break  # close this truck
            if load > 0 or route[-1] not in inst.facs:
                route.append(inst.near_fac[cur])
            route.append(d)
            if len(route) <= 3 and i < len(seq) and route[1] in inst.facs:
                i += 1  # safety: a single site cannot be served in one shift
            vehicles.append(route)
    return vehicles


def evaluate(inst, vehicles):
    """Returns (Z1 cost SAR, Z2 kg CO2, extra stats)."""
    p = inst.p
    dist_tot = time_tot = co2 = 0.0
    for r in vehicles:
        load, t = 0.0, 0.0
        for a, b in zip(r[:-1], r[1:]):
            d = inst.dist[a, b]
            fuel = d * (p["rho0"] + (p["rho1"] - p["rho0"]) * load / p["Q"])
            co2 += p["gamma"] * fuel
            dist_tot += d
            t += inst.time[a, b] + inst.s[b]
            if b in inst.facs:
                load = 0.0; t += p["unload"]
            else:
                load += inst.q[b]
        time_tot += t
    K = len(vehicles)
    z1 = p["f"] * K + p["c_d"] * dist_tot + p["c_t"] * time_tot / 3600.0
    return z1, co2, dict(K=K, km=dist_tot, hours=time_tot / 3600.0)


def check(inst, vehicles):
    """Feasibility check: every site once, capacity, working time."""
    p = inst.p
    seen = []
    for r in vehicles:
        load, t = 0.0, 0.0
        assert r[0] == r[-1] and r[0] in inst.depots
        assert r[-2] in inst.facs, "must unload before returning"
        for a, b in zip(r[:-1], r[1:]):
            t += inst.time[a, b] + inst.s[b]
            if b in inst.facs:
                load = 0.0; t += p["unload"]
            elif b not in inst.depots:
                load += inst.q[b]; seen.append(b)
                assert load <= p["Q"] + 1e-6, "capacity"
        assert t <= p["WT"] + 1e-6, f"time {t/3600:.2f} h"
    assert sorted(seen) == sorted(inst.sites.tolist()), "coverage"
    return True


def two_opt(inst, perm, max_pass=20):
    """Distance-based 2-opt applied to each depot's sub-sequence of the giant tour
    (open path starting at the depot). Returns a new permutation grouped by depot."""
    perm = np.asarray(perm)
    sites = inst.sites[perm]
    out = []
    for d in inst.depots:
        idx = perm[inst.home[sites] == d]
        if len(idx) < 4:
            out.append(idx); continue
        path = np.concatenate([[d], inst.sites[idx]])        # node ids, position 0 = depot
        D = inst.dist
        n = len(path)
        for _ in range(max_pass):
            improved = False
            for i in range(1, n - 1):
                j = np.arange(i + 1, n)
                a, b = path[i - 1], path[i]
                c = path[j]
                nxt = np.where(j + 1 < n, path[np.minimum(j + 1, n - 1)], -1)
                old = D[a, b] + np.where(nxt >= 0, D[c, np.maximum(nxt, 0)], 0)
                new = D[a, c] + np.where(nxt >= 0, D[b, np.maximum(nxt, 0)], 0)
                g = old - new
                k = np.argmax(g)
                if g[k] > 1e-9:
                    jj = j[k]
                    path[i:jj + 1] = path[i:jj + 1][::-1]
                    improved = True
            if not improved:
                break
        out.append(path[1:] - inst.sites[0])
    return np.concatenate(out)
