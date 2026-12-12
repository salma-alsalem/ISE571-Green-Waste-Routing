"""Run experiment jobs in parallel: python exp.py jobs_name"""
import sys, os, pickle, time, itertools
import numpy as np
from multiprocessing import Pool
from wcvrp import Instance
from algos import nsga2, acs
BUDGET = 12000
_cache = {}
def get_inst(key):
    if key not in _cache:
        import dammam
        _cache[key] = (Instance(int(key[1:]), seed=1) if key[0] == 'L' else
                       dammam.load() if key == 'DMM' else dammam.load_event())
    return _cache[key]
def make(algo, **over):
    base = {'NSGA-II': dict(pop=60, pm=0.2, pc=0.9), 'A-NSGA-II': dict(pop=60, pm=0.2, pc=0.9, adaptive=True),
            'ACS': dict(ants=30, rho=0.1, r0=0.9, beta=2.0), 'A-ACS': dict(ants=30, rho=0.1, r0=0.9, beta=2.0, adaptive=True)}[algo]
    base.update(over); return base
def run(job):
    inst_key, algo, tag, kw, seed = job
    fn = out = None
    path = f"res/{inst_key}__{algo}__{tag}__{seed}.pkl"
    if os.path.exists(path): return path
    I = get_inst(inst_key)
    if 'NSGA' in algo:
        kw = dict(kw); kw['gens'] = BUDGET // kw['pop']; r = nsga2(I, seed=seed, **kw)
    else:
        kw = dict(kw); kw['iters'] = BUDGET // kw['ants']; r = acs(I, seed=seed, **kw)
    pickle.dump(dict(F=r['F'], X=r['X'], hist=r['hist'], time=r['time'], kw=kw), open(path, 'wb'))
    print(time.strftime('%H:%M:%S'), path, len(r['F']), r['F'].min(0).round(), round(r['time']), flush=True)
    return path
def jobs(name):
    J = []
    if name == 'main':
        for key, runs in [('L100', 10), ('L200', 10)]:
            for algo in ['NSGA-II', 'A-NSGA-II', 'ACS', 'A-ACS']:
                J += [(key, algo, 'base', make(algo), s) for s in range(runs)]
    if name == 'sweep':
        sw = [('NSGA-II', 'pm', [0.05, 0.5]), ('NSGA-II', 'pop', [30, 120]), ('NSGA-II', 'pc', [0.6]),
              ('ACS', 'rho', [0.05, 0.3]), ('ACS', 'r0', [0.5, 0.7]), ('ACS', 'beta', [1.0, 5.0]), ('ACS', 'ants', [15, 60])]
        for algo, p, vals in sw:
            for v in vals:
                J += [('L100', algo, f'{p}={v}', make(algo, **{p: v}), s) for s in range(5)]
    if name == 'dmm':
        for algo in ['NSGA-II', 'A-NSGA-II', 'ACS', 'A-ACS']:
            J += [('DMM', algo, 'base', make(algo), s) for s in range(10)]
    if name == 'ablation':
        for tag, kw in [('rho_only', dict(adapt_rho=True)), ('beta_only', dict(adapt_beta=True)),
                        ('r0_only', dict(adapt_r0=True)), ('beta_down', dict(adaptive=True, beta_range=(1.5, 0.5)))]:
            J += [('L100', 'A-ACS', tag, make('A-ACS', **{**kw, 'adaptive': kw.get('adaptive', False)}), s) for s in range(5)]
        for tag, kw in [('pm_only', dict(adapt_pm=True)), ('theta_only', dict(adapt_theta=True))]:
            J += [('L100', 'A-NSGA-II', tag, make('A-NSGA-II', **{**kw, 'adaptive': False}), s) for s in range(5)]
    if name == 'acsr0':     # adaptive ACS keeping only the rule selected by the ablation
        kw = make('A-ACS', adaptive=False, adapt_r0=True)
        J += [('L100', 'A-ACS', 'r0_only', kw, s) for s in range(5, 10)]
        J += [(k, 'A-ACS', 'r0_only', kw, s) for k in ['L200', 'DMM'] for s in range(10)]
    if name == 'v123':      # single-rule adaptive versions on every instance (5 runs)
        for k in ['L200', 'DMM']:
            J += [(k, 'A-NSGA-II', 'pm_only', make('A-NSGA-II', adaptive=False, adapt_pm=True), s) for s in range(5)]
            J += [(k, 'A-NSGA-II', 'theta_only', make('A-NSGA-II', adaptive=False, adapt_theta=True), s) for s in range(5)]
        for k in ['L100', 'L200', 'DMM']:
            J += [(k, 'A-ACS', 'time_only', make('A-ACS', adaptive=False, adapt_rho=True, adapt_beta=True), s) for s in range(5)]
    if name == 'ql':        # Q-learning parameter control (10 runs)
        for k in ['L100', 'L200', 'DMM']:
            J += [(k, 'A-NSGA-II', 'ql', make('A-NSGA-II', adaptive=False, ql=True), s) for s in range(10)]
            J += [(k, 'A-ACS', 'ql', make('A-ACS', adaptive=False, ql=True), s) for s in range(10)]
    if name == 'event':
        for algo in ['A-NSGA-II', 'ACS']:
            J += [('DMMEV', algo, 'base', make(algo), s) for s in range(5)]
    return J
if __name__ == '__main__':
    os.makedirs('res', exist_ok=True)
    J = [j for n in sys.argv[1:] for j in jobs(n)]
    J.sort(key=lambda j: -int(j[0][1:]) if j[0][0] == 'L' else 0)   # big first
    with Pool(2) as p:
        for _ in p.imap_unordered(run, J): pass
    print('DONE', flush=True)
