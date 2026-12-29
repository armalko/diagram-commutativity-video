"""Paired scene-level sensitivity of pooled IDF1, using raw TrackEval counts."""
from pathlib import Path
from itertools import combinations_with_replacement
from math import factorial, prod
import csv
import json
import numpy as np
from lu_transfer.eval_mot import SCENES, DETECTORS

HERE = Path(__file__).parent
METHODS = ('release base split235 split235_fixed split1235 split1235_fixed '
           'triangle235 triangle235_fixed slowsplit235 slowsplit235_fixed '
           'slowtriangle235 slowtriangle235_fixed bridge bridge_fixed local local_fixed revbridge revlocal revbridge_mass revbridge_identity').split()


def pooled(matrix):
    tp,fp,fn = matrix.T
    return 200*tp/(2*tp+fp+fn)


def main():
    results = {m:json.loads((HERE/'scores'/f'{m}.json').read_text()) for m in METHODS}
    n = len(SCENES)
    freq = np.array([np.bincount(a,minlength=n) for a in combinations_with_replacement(range(n),n)])
    weights = np.array([factorial(n)//prod(factorial(v) for v in x) for x in freq])
    assert sum(weights)==n**n
    leave = np.ones((n,n),int)-np.eye(n,dtype=int)
    counts = {m:np.array([[v['id_counts'][s+'-'+d] for d in DETECTORS] for s in SCENES]).sum(1)
              for m,v in results.items()}
    def delta(m,ref):
        boot = pooled(freq@counts[m])-pooled(freq@counts[ref])
        ix = np.argsort(boot)
        q = boot[ix][np.searchsorted(weights[ix].cumsum()/n**n,[.025,.975])]
        loo = pooled(leave@counts[m])-pooled(leave@counts[ref])
        return q,loo
    with (HERE/'comparison.csv').open('w',newline='') as file:
        out = csv.writer(file)
        out.writerow(['method','HOTA','IDF1','MOTA','IDSW','delta_IDF1','paired_p025','paired_p975',
                      'leave_one_out_min','leave_one_out_max',*['delta_'+s for s in (*DETECTORS,*SCENES)]])
        for m,v in results.items():
            scores = v['combined']
            assert np.isclose(pooled(counts[m].sum(0)),scores['IDF1'],rtol=0,atol=1e-9)
            q,loo = delta(m,'base')
            ds = [v[s]['IDF1']-results['base'][s]['IDF1'] for s in (*DETECTORS,*SCENES)]
            row = [m,*[scores[k] for k in ['HOTA','IDF1','MOTA','IDSW']],
                   scores['IDF1']-results['base']['combined']['IDF1'],*q,loo.min(),loo.max(),*ds]
            out.writerow([round(x,6) if isinstance(x,float) else x for x in row])
    for a,b in [('split235','triangle235'),('slowsplit235_fixed','slowtriangle235_fixed'),
                ('bridge','local'),('bridge_fixed','local_fixed'),('revbridge','revlocal')]:
        print(a,'vs',b,results[a]['combined']['IDF1']-results[b]['combined']['IDF1'],delta(a,b)[0])


if __name__=='__main__':
    main()
