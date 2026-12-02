"""Maps and animations for the Dammam case: static district map, animated GIF, interactive folium map."""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
from wcvrp import decode, evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
CITY_FILL = {"Dammam": "#e8eef7", "Al-Khobar": "#eaf4ec", "Dhahran": "#f7efe4"}
TRUCK_COLORS = ["#257de0", "#f47230", "#00b894", "#d6336c", "#7048e8", "#f2a600", "#1098ad",
                "#c2255c", "#2f9e44", "#e8590c", "#4263eb", "#862e9c", "#5c940d", "#a61e4d"]


def load_districts(path=None):
    return json.load(open(path or os.path.join(HERE, "data", "districts_dmm.geojson"), encoding="utf-8"))


def draw_districts(ax, gj, alpha=1.0):
    patches, colors = [], []
    for f in gj["features"]:
        ring = np.array(f["geometry"]["coordinates"][0])
        patches.append(MplPolygon(ring, closed=True))
        colors.append(CITY_FILL.get(f["properties"]["city"], "#eeeeee"))
    pc = PatchCollection(patches, facecolor=colors, edgecolor="#b8b8b8", linewidth=0.3, alpha=alpha, zorder=0)
    ax.add_collection(pc)


def plan_of(inst, X):
    perm, th = X
    return decode(inst, perm, th)


def truck_legs(inst, route):
    """Split one truck route into legs with the load carried on each leg."""
    legs, load = [], 0.0
    for a, b in zip(route[:-1], route[1:]):
        legs.append((a, b, load))
        load = 0.0 if b in inst.facs else load + inst.q[b]
    return legs


def static_map(inst, X, ax, title="", gj=None, show_stadium=False):
    gj = gj or load_districts()
    draw_districts(ax, gj)
    V = plan_of(inst, X)
    for k, r in enumerate(V):
        c = TRUCK_COLORS[k % len(TRUCK_COLORS)]
        ax.plot(inst.lng[r], inst.lat[r], color=c, lw=1.1, alpha=0.9, zorder=2)
    S = inst.sites
    ax.scatter(inst.lng[S], inst.lat[S], s=np.clip(inst.q[S] / 60, 4, 30), color="#444444", alpha=0.7,
               zorder=3, linewidths=0, label="collection point (size = waste)")
    ax.scatter(inst.lng[inst.depots], inst.lat[inst.depots], marker="s", s=60, color="black",
               edgecolor="white", zorder=4, label="depot (assumed)")
    ax.scatter(inst.lng[inst.facs], inst.lat[inst.facs], marker="*", s=220, color="#c0392b",
               edgecolor="white", zorder=4, label="landfill")
    if show_stadium:
        from dammam import STADIUM
        ax.scatter([STADIUM[1]], [STADIUM[0]], marker="P", s=120, color="#7048e8", edgecolor="white",
                   zorder=5, label="Aramco Stadium")
    for name, (la, ln) in {"Dammam": (26.43, 50.07), "Al-Khobar": (26.27, 50.20), "Dhahran": (26.30, 50.12)}.items():
        ax.text(ln, la, name, fontsize=8, fontweight="bold", color="#555555", ha="center", zorder=6)
    ax.set_xlim(49.80, 50.26); ax.set_ylim(26.04, 26.58); ax.set_aspect(1.1)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=10)
    return V


def animate(inst, X, path, title="Dammam case: one working day", fps=10, seconds=12, gj=None):
    """Animated GIF: every truck moves along its route; colour of the truck marker shows how full it is."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib import cm
    gj = gj or load_districts()
    V = plan_of(inst, X)
    sp = inst.p["speed"] / 3600.0
    tracks = []
    for r in V:   # (time, lng, lat, load) samples along the route
        t, load, pts = 0.0, 0.0, [(0.0, inst.lng[r[0]], inst.lat[r[0]], 0.0)]
        for a, b in zip(r[:-1], r[1:]):
            dt = inst.dist[a, b] / sp
            pts.append((t + dt, inst.lng[b], inst.lat[b], load))
            t += dt
            if b in inst.facs:
                load = 0.0; t += inst.p["unload"]
            else:
                load += inst.q[b]; t += inst.s[b]
            pts.append((t, inst.lng[b], inst.lat[b], load))
        tracks.append(np.array(pts))
    T = max(tr[-1, 0] for tr in tracks)
    frames = int(fps * seconds)
    fig, ax = plt.subplots(figsize=(5.2, 5.6), dpi=72)
    draw_districts(ax, gj)
    S = inst.sites
    ax.scatter(inst.lng[S], inst.lat[S], s=5, color="#888888", zorder=1)
    ax.scatter(inst.lng[inst.facs], inst.lat[inst.facs], marker="*", s=240, color="#c0392b", edgecolor="white", zorder=4)
    ax.scatter(inst.lng[inst.depots], inst.lat[inst.depots], marker="s", s=60, color="black", edgecolor="white", zorder=4)
    ax.set_xlim(49.80, 50.26); ax.set_ylim(26.04, 26.58); ax.set_aspect(1.1); ax.axis("off")
    trails = [ax.plot([], [], color=TRUCK_COLORS[k % len(TRUCK_COLORS)], lw=1.2, alpha=0.85, zorder=2)[0]
              for k in range(len(V))]
    dots = ax.scatter(np.zeros(len(V)), np.zeros(len(V)), s=70, c=np.zeros(len(V)), cmap="RdYlGn_r",
                      vmin=0, vmax=1, edgecolor="black", linewidths=0.6, zorder=5)
    txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, fontsize=10, va="top", fontweight="bold")
    ax.set_title(title, fontsize=11)
    cb = fig.colorbar(dots, ax=ax, fraction=0.035, pad=0.01)
    cb.set_label("truck load (0 = empty, 1 = full)", fontsize=8)

    def pos(tr, t):
        i = np.searchsorted(tr[:, 0], t)
        if i <= 0:
            return tr[0, 1], tr[0, 2], tr[0, 3], 1
        if i >= len(tr):
            return tr[-1, 1], tr[-1, 2], 0.0, len(tr)
        a, b = tr[i - 1], tr[i]
        w = 0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
        return a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]), a[3], i

    def update(f):
        t = T * f / (frames - 1)
        xy, loads = [], []
        for k, tr in enumerate(tracks):
            x, y, ld, i = pos(tr, t)
            xy.append((x, y)); loads.append(ld / inst.p["Q"])
            trails[k].set_data(list(tr[:i, 1]) + [x], list(tr[:i, 2]) + [y])
        dots.set_offsets(xy); dots.set_array(np.array(loads))
        h = 6 + t / 3600.0
        txt.set_text(f"{int(h):02d}:{int((h % 1) * 60):02d}   trucks on the road: {len(V)}")
        return trails + [dots, txt]

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def folium_map(inst, plans, path=None, gj=None):
    """Interactive map: one layer per plan, animated route lines (AntPath), popups on every point.
    plans: dict name -> (instance, X) with X = (permutation, theta)."""
    import folium
    from folium.plugins import AntPath, Fullscreen, MiniMap
    gj = gj or load_districts()
    m = folium.Map(location=[26.36, 50.07], zoom_start=11, tiles=None, control_scale=True)
    # Esri tiles need no key and work inside Colab/Jupyter (the OpenStreetMap tile server blocks embedded maps)
    esri = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"
    attr = "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, USGS, NGA, OpenStreetMap contributors"
    folium.TileLayer(esri.format("World_Street_Map"), attr=attr, name="Streets (Esri)", show=True).add_to(m)
    folium.TileLayer(esri.format("Canvas/World_Light_Gray_Base"), attr=attr, name="Light grey (Esri)", show=False).add_to(m)
    folium.TileLayer(esri.format("World_Imagery"), attr=attr, name="Satellite (Esri)", show=False).add_to(m)
    folium.GeoJson(gj, name="Districts", style_function=lambda f: {
        "fillColor": {"Dammam": "#4c6ef5", "Al-Khobar": "#2f9e44", "Dhahran": "#e8590c"}.get(f["properties"]["city"], "#999"),
        "color": "#666", "weight": 0.6, "fillOpacity": 0.08},
        tooltip=folium.GeoJsonTooltip(fields=["district", "city"], aliases=["District", "City"])).add_to(m)
    first = True
    for name, (I, X) in plans.items():
        V = plan_of(I, X)
        z1, z2, st = evaluate(I, V)
        fg = folium.FeatureGroup(name=f"{name}: {z1:,.0f} SAR, {z2:,.0f} kg CO2, {st['K']} trucks", show=first)
        for k, r in enumerate(V):
            c = TRUCK_COLORS[k % len(TRUCK_COLORS)]
            km = sum(I.dist[a, b] for a, b in zip(r[:-1], r[1:]))
            trips = sum(1 for n in r if n in I.facs)
            AntPath([[I.lat[n], I.lng[n]] for n in r], color=c, weight=3, delay=900, opacity=0.85,
                    tooltip=f"Truck {k + 1}: {km:.0f} km, {trips} landfill trip(s)").add_to(fg)
        fg.add_to(m)
        first = False
    pts = folium.FeatureGroup(name="Collection points", show=True)
    for i in inst.sites:
        folium.CircleMarker([inst.lat[i], inst.lng[i]], radius=2 + inst.q[i] / 400, color="#333", weight=0.5,
                            fill=True, fill_opacity=0.7,
                            popup=f"Site {i}: {inst.q[i]:.0f} kg, service {inst.s[i] / 60:.0f} min").add_to(pts)
    pts.add_to(m)
    for d in inst.depots:
        folium.Marker([inst.lat[d], inst.lng[d]], tooltip="Depot (assumed)",
                      icon=folium.Icon(color="black", icon="truck", prefix="fa")).add_to(m)
    for f in inst.facs:
        folium.Marker([inst.lat[f], inst.lng[f]], tooltip="Dammam MSW landfill",
                      icon=folium.Icon(color="red", icon="trash", prefix="fa")).add_to(m)
    from dammam import STADIUM
    folium.Marker(STADIUM, tooltip="Aramco Stadium (AFC Asian Cup 2027)",
                  icon=folium.Icon(color="purple", icon="futbol", prefix="fa")).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    Fullscreen().add_to(m)
    MiniMap(tile_layer=folium.TileLayer(esri.format("World_Street_Map"), attr=attr), toggle_display=True).add_to(m)
    title = ('<div style="position:fixed;top:10px;left:50px;z-index:9999;background:white;padding:6px 12px;'
             'border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);font:14px sans-serif">'
             '<b>Green waste collection routing: Dammam, Al-Khobar, Dhahran</b><br>'
             '<span style="font-size:12px">Each colour is one truck; moving dashes show the driving direction. '
             'Switch plans in the layer box.</span></div>')
    m.get_root().html.add_child(folium.Element(title))
    if path:
        m.save(path)
    return m
