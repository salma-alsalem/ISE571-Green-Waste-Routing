import json, time
from multiprocessing import Pool
import exp
def one(args):
    inst, label, algo, kw = args
    I = exp.get_inst(inst); kw = dict(kw)
    if 'NSGA' in algo: kw['gens'] = exp.BUDGET // kw['pop']; r = exp.nsga2(I, seed=0, **kw)
    else: kw['iters'] = exp.BUDGET // kw['ants']; r = exp.acs(I, seed=0, **kw)
    return inst, label, r['time']
V = [('NSGA-II','NSGA-II',exp.make('NSGA-II')),('A-NSGA-II','A-NSGA-II',exp.make('A-NSGA-II')),('ACS','ACS',exp.make('ACS')),
     ('A-ACS','A-ACS',exp.make('A-ACS')),('A-ACS-r0','A-ACS',exp.make('A-ACS',adaptive=False,adapt_r0=True))]
J = [(i, l, a, k) for i in ['DMM','L200','L100'] for l, a, k in V]
with Pool(2) as p: out = p.map(one, J, chunksize=1)
json.dump(out, open('timing.json','w')); print(out)
