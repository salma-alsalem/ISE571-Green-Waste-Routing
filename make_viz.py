"""Build the README/notebook visuals: route maps, animated GIF, interactive map, pipeline diagram."""
import numpy as np, matplotlib.pyplot as plt, os
import dammam, viz
from analysis import load, load_packed
R = load() if os.path.exists('res') else load_packed()
I, EV = dammam.load(), dammam.load_event()
def best(inst_key):
    F, X = [], []
    for k, v in R.items():
        if k[0] == inst_key:
            for r in v: F += list(r['F']); X += list(r['X'])
    F = np.array(F); return X[int(np.argmin(F[:, 0]))], X[int(np.argmin(F[:, 1]))]
cheap, green = best('DMM'); ev_cheap, _ = best('DMMEV')
gj = viz.load_districts()
fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
viz.static_map(I, cheap, axs[0], 'Cheapest plan (normal day)', gj)
viz.static_map(EV, ev_cheap, axs[1], 'Cheapest plan (AFC Asian Cup match day)', gj, show_stadium=True)
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=8, frameon=False)
plt.tight_layout(rect=(0,0.05,1,1)); plt.savefig('figs/routes_map.png', dpi=140); plt.close()
viz.animate(I, cheap, 'figs/trucks_day.gif', gj=gj)
viz.folium_map(I, {'Cheapest plan': (I, cheap), 'Greenest plan': (I, green), 'Match-day plan': (EV, ev_cheap)},
               'maps/dammam_routes.html', gj)
print('done')
