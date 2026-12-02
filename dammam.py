"""Dammam-Khobar-Dhahran case instance built only from public data.

Sources
- District boundaries: homaily/Saudi-Arabia-Regions-Cities-and-Districts (GitHub, public).
- Population (GASTAT census 2022): Dammam 1,386,166; Al-Khobar 658,600; Dhahran 143,936.
- Landfill: Dammam MSW landfill near the Dammam-Abqaiq highway, about (26.16 N, 49.86 E)
  (Al Khaldi et al., J. Geogr. Inf. Syst., 2021).
Assumptions (stated in the paper)
- Collection points are clusters of 2 to 6 steel containers of 2 yd3 (1.53 m3), 80 % full,
  loose density 150 kg/m3; they are sampled inside district polygons, with the number of
  points per city proportional to population and per district proportional to area
  (capped at 10 km2); airport, seaport, industrial and university districts are excluded.
- Service time 60 s per container + 60 s positioning; truck payload 8 t (22 yd3 compactor);
  one depot per city at the area-weighted centroid of its districts; urban speed 40 km/h;
  unloading at the landfill 20 min.
"""
import json, urllib.request
import numpy as np

DISTRICTS_URL = ("https://raw.githubusercontent.com/homaily/"
                 "Saudi-Arabia-Regions-Cities-and-Districts/master/json/districts.json")
CITIES = {13: ("Dammam", 1386166), 31: ("Al-Khobar", 658600), 227: ("Dhahran", 143936)}
LANDFILL = (26.16, 49.86)
EXCLUDE = ("Airport", "Seaport", "Industrial", "Energy Park", "University", "Port")
PARAMS = dict(Q=8000.0, speed=40.0, unload=1200.0)


def _poly_area_km2(poly):
    lat, lng = poly[:, 0], poly[:, 1]
    x = np.radians(lng) * 6371 * np.cos(np.radians(lat.mean()))
    y = np.radians(lat) * 6371
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _inside(poly, lat, lng):
    from matplotlib.path import Path
    return Path(poly).contains_point((lat, lng))


def generate(n_sites=200, seed=7, districts_path=None):
    """Return a list of node rows (dict) for the case instance."""
    rng = np.random.default_rng(seed)
    if districts_path:
        data = json.load(open(districts_path))
    else:
        with urllib.request.urlopen(DISTRICTS_URL, timeout=300) as r:
            data = json.loads(r.read().decode())
    dist = {}
    for d in data:
        cid = int(d["city_id"])
        if cid in CITIES and d.get("boundaries"):
            b = json.loads(d["boundaries"]) if isinstance(d["boundaries"], str) else d["boundaries"]
            poly = np.array(b[0], float)
            if len(poly) >= 3 and not any(k in d["name_en"] for k in EXCLUDE):
                dist.setdefault(cid, []).append((d["name_en"], poly, _poly_area_km2(poly)))
    pop = np.array([CITIES[c][1] for c in CITIES], float)
    n_city = np.round(n_sites * pop / pop.sum()).astype(int)
    n_city[0] += n_sites - n_city.sum()
    depots, sites = [], []
    for (cid, (cname, _)), nc in zip(CITIES.items(), n_city):
        ds = dist[cid]
        areas = np.minimum(np.array([a for _, _, a in ds]), 10.0)   # cap sparse peripheral districts
        cen = np.array([p.mean(0) for _, p, _ in ds])
        dlat, dlng = (cen * areas[:, None]).sum(0) / areas.sum()
        depots.append(dict(kind="depot", city=cname, district="(assumed depot)", lat=dlat, lng=dlng,
                           q_kg=0.0, service_s=0.0))
        pick = rng.choice(len(ds), size=nc, p=areas / areas.sum())
        for k in pick:
            name, poly, _ = ds[k]
            lo, hi = poly.min(0), poly.max(0)
            for _ in range(1000):
                la, ln = rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])
                if _inside(poly, la, ln):
                    break
            m = int(rng.integers(2, 7))                       # containers in the cluster
            sites.append(dict(kind="site", city=cname, district=name, lat=la, lng=ln,
                              q_kg=round(m * 1.53 * 0.8 * 150.0, 1), service_s=60.0 * m + 60.0))
    fac = [dict(kind="facility", city="Dammam", district="Dammam MSW landfill",
                lat=LANDFILL[0], lng=LANDFILL[1], q_kg=0.0, service_s=0.0)]
    rows = depots + fac + sites
    for i, r in enumerate(rows):
        r["id"] = i
    return rows


def to_instance(rows):
    from wcvrp import Instance
    return Instance.from_table([r["kind"] for r in rows], [r["lat"] for r in rows],
                               [r["lng"] for r in rows], [r["q_kg"] for r in rows],
                               [r["service_s"] for r in rows], params=PARAMS)


def save_csv(rows, path):
    import csv
    cols = ["id", "kind", "city", "district", "lat", "lng", "q_kg", "service_s"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(r[c], 6) if isinstance(r[c], float) else r[c]) for c in cols})


def load_csv(path_or_url):
    import csv, io
    if path_or_url.startswith("http"):
        with urllib.request.urlopen(path_or_url, timeout=60) as r:
            txt = r.read().decode("utf-8")
    else:
        txt = open(path_or_url, encoding="utf-8").read()
    rows = list(csv.DictReader(io.StringIO(txt)))
    for r in rows:
        for c in ["lat", "lng", "q_kg", "service_s"]:
            r[c] = float(r[c])
    return rows


def load():
    import os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dammam_case.csv")
    return to_instance(load_csv(p))


STADIUM = (26.365, 50.181)      # Aramco Stadium, Al-Khobar (47,000 seats; AFC Asian Cup 2027 venue)


def match_day(rows, seats=47000, kg_per_fan=0.44, surge=1.3, radius_km=3.0, n_nodes=4):
    """Match-day scenario: stadium waste (seats x kg/fan, medium case) split over n_nodes
    skip points at the stadium, and demand x `surge` at sites within `radius_km`."""
    from wcvrp import haversine
    out = [dict(r) for r in rows]
    for r in out:
        if r["kind"] == "site" and haversine(r["lat"], r["lng"], *STADIUM) <= radius_km:
            r["q_kg"] = round(r["q_kg"] * surge, 1)
            r["service_s"] = round(r["service_s"] * surge, 1)
    total = seats * kg_per_fan
    for k in range(n_nodes):
        out.append(dict(kind="site", city="Al-Khobar", district="Aramco Stadium (match day)",
                        lat=STADIUM[0] + 0.001 * (k - 1.5), lng=STADIUM[1], q_kg=round(total / n_nodes, 1),
                        service_s=1200.0))
    for i, r in enumerate(out):
        r["id"] = i
    return out


def load_event():
    import os
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dammam_case.csv")
    return to_instance(match_day(load_csv(p)))
