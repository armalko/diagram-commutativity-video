"""Convenience entry point. Temp datasets stay outside the distributable outputs."""
from pathlib import Path
import argparse
import os
import sys
import subprocess

def run():
    os.chdir(Path(__file__).resolve().parent)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['smoke','main','full','tables','verify','frontier','holdout'])
    p.add_argument('--root',type=Path)
    p.add_argument('--device',default='auto',choices=['auto','cpu','mps','cuda'])
    p.add_argument('--figures',type=Path,default=Path('replication/figures'))
    a=p.parse_args()
    root=a.root if a.root else (Path('results') if a.mode in ('tables','verify') else Path('replication')/a.mode)
    if a.mode not in ('tables','verify') and root.resolve()==Path('results').resolve():
        raise SystemExit('The included archive is read-only by convention. Choose a fresh --root to train.')
    env=os.environ.copy()
    env.setdefault('VECLIB_MAXIMUM_THREADS','2')
    env.setdefault('MPLCONFIGDIR',str(Path('.work/matplotlib').resolve()))
    def cmd(*parts):
        argv=[sys.executable,'-u']+list(map(str,parts))
        print('>', ' '.join(argv),flush=True)
        subprocess.run(argv,check=True,env=env)
    rt=['--root',root]
    if a.mode=='verify':
        cmd('verify_results.py',*rt)
        return
    if a.mode=='tables':
        for script in ['analyse','postprocess','downstream','summarize_extra']:
            cmd(script+'.py',*rt)
        if (root/'visibility/runs.csv').exists():
            cmd('visibility_summary.py',*rt)
        if (root/'holdout/clips.csv').exists():
            cmd('holdout_stats.py',*rt)
        cmd('verify_results.py',*rt)
        cmd('figures.py',*rt,'--out',a.figures)
        return
    root.mkdir(parents=True,exist_ok=True)
    if a.mode=='holdout':
        cmd('holdout.py','--root','results','--out',root,'--fetch')
        return
    if a.mode=='frontier':
        cmd('-m','pytest','-q','tests/test_frontier.py','tests/test_cover.py','tests/test_forks.py')
        cmd('frontier_audit.py',*rt)
        cmd('cover_audit.py',*rt)
        return
    device=a.device
    if device=='auto':
        import torch
        device='cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    de=['--device',device]
    cmd('-m','pytest','-q','tests')
    cmd('check_graphs.py')
    cmd('basis.py',*rt)
    if a.mode=='smoke':
        cmd('run.py',*de,'--out',root/'mini','--methods','ce','mc','dfs','--seeds',11,
            '--grid',1,'--steps',12,'--eval-every',12,'--n-train',32,
            '--n-val',8,'--n-test',12,'--batch',4)
        print('Small pipeline passed. Its F1 is not a research result.')
        return
    cmd('run.py',*de,'--out',root/'main')
    if a.mode=='main':
        cmd('series.py',*rt,*de,'--sets','repeat')
        cmd('analyse.py',*rt)
        return
    devices=['cpu'] if device=='cpu' else ['cpu',device]
    cmd('series.py',*rt,*de)
    cmd('extensions.py',*rt,*de)
    cmd('verification.py',*rt)
    cmd('diagnostic.py',*rt,*de)
    cmd('crosscheck.py',*rt,*de)
    cmd('certify.py',*rt)
    cmd('benchmark.py','--output',root/'profile.json','--devices',*devices)
    cmd('cost_benchmark.py','--out',root/'prefix_timing.csv','--devices',*devices)
    cmd('lag_bench.py',*rt,'--devices',*devices)
    cmd('training_bench.py',*rt,'--devices',*devices)
    cmd('vote_bench.py',*rt)
    cmd('mot17.py','--fetch',*rt)
    cmd('run_real.py',*de,'--out',root/'real')
    cmd('run_real.py',*de,'--out',root/'real_gt','--kind','gt','--methods','ce','mc','dfs','partial')
    cmd('rerank.py',*rt)
    cmd('generalize.py',*rt)
    cmd('mot20.py',*rt,'--fetch')
    cmd('root_audit.py',*rt,'--proxy')
    cmd('track_eval.py',*rt)
    cmd('inference_controls.py',*rt)
    cmd('basis_study.py',*rt,*de)
    cmd('visibility.py',*rt)
    cmd('holdout.py',*rt,'--fetch','--out',root/'holdout')
    cmd('sampling_audit.py','--out',root/'sampling')
    cmd('frontier_audit.py',*rt)
    cmd('cover_audit.py',*rt)
    cmd('fork_audit.py',*rt)
    cmd('reproduce.py','tables',*rt,'--figures',a.figures)
    print('The example clips in the demo use the archived model, independently of new training.')

if __name__=='__main__':
    run()
