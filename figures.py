import numpy as np, matplotlib.pyplot as plt
from analysis import *
import dammam
from algos import pareto_filter
R = load() if os.path.exists('res') else load_packed()
os.makedirs('figs', exist_ok=True)
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35))
fig_fronts(R, 'L100', axs[0], '(a) Pareto fronts, L100')
fig_fronts(R, 'DMM', axs[1], '(b) Pareto fronts, Dammam')
fig_convergence(R, 'DMM', axs[2], '(c) HV convergence, Dammam')
for ax in axs: ax.title.set_fontsize(8); ax.xaxis.label.set_fontsize(7); ax.yaxis.label.set_fontsize(7); ax.tick_params(labelsize=6)
axs[0].legend(frameon=False, fontsize=5.5); axs[1].legend().remove(); axs[2].legend(frameon=False, fontsize=5.5)
axs[1].ticklabel_format(useOffset=False, style='plain')
plt.tight_layout(pad=0.3); plt.savefig('figs/fig_fronts.pdf'); plt.savefig('figs/fig_fronts.png', dpi=200)
I = dammam.load()
F = []; X = []
for k, v in R.items():
    if k[0] == 'DMM':
        for r in v: F += list(r['F']); X += list(r['X'])
F = np.array(F)
fig, axs = plt.subplots(1, 2, figsize=(3.5, 2.2))
for ax, i, t in [(axs[0], np.argmin(F[:, 0]), '(a) cheapest plan'), (axs[1], np.argmin(F[:, 1]), '(b) greenest plan')]:
    fig_routes(I, X[i], ax, t); ax.title.set_fontsize(7); ax.tick_params(labelsize=5)
    ax.xaxis.label.set_fontsize(6); ax.yaxis.label.set_fontsize(6)
axs[1].legend().remove(); axs[1].set_ylabel('')
axs[0].legend(frameon=False, fontsize=5, loc='lower left')
plt.tight_layout(pad=0.2); plt.savefig('figs/fig_routes.pdf'); plt.savefig('figs/fig_routes.png', dpi=200)
print('ok')
