"""Evaluate one or more tracker predictions and retain the scene-level counts."""
import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from lu_transfer.eval_mot import evaluate_pooled,recombine,SCENES,DETECTORS

def score(method):
    root = Path('.work/lu')
    directory = root/'release/output/MOT17' if method=='release' else root/'pred'/method
    details = {}
    result = evaluate_pooled({method:directory},SCENES,DETECTORS,details=details)[method]
    detail = details[method]
    for scene in SCENES:
        result[scene] = recombine(detail,[f'{scene}-{d}' for d in DETECTORS])
    for detector in DETECTORS:
        result[detector] = recombine(detail,[f'{s}-{detector}' for s in SCENES])
    result['id_counts'] = {k:[int(v['Identity'][m]) for m in ['IDTP','IDFP','IDFN']] for k,v in detail.items()}
    out = Path('lu_transfer/scores')
    out.mkdir(parents=True,exist_ok=True)
    (out/f'{method}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(method,result['combined'],flush=True)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('methods',nargs='+')
    p.add_argument('--jobs',type=int,default=5)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(score,args.methods))
