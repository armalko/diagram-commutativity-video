"""Run additional paired experiments. Select parts with --sets. Resumable."""
import argparse
from pathlib import Path
import sys
import json
from run import args as get_args, run

REPEAT=[59,71,83,97,109,127,149]
DEFAULT=[11,23,47]
EXTRA=[59,71,83]
SETS={
    'repeat': (REPEAT,['ce','mc','dfs'],{}),
    'sparse': (DEFAULT,['ce','mc','dfs','triangle'],{'drop':0.2}),
    'triangle_free': (DEFAULT,['ce','mc','dfs'],{'gaps':[2,3]}),
    'label01':(DEFAULT,['ce','mc','dfs'],{'fraction':.01}),
    'label05':(DEFAULT,['ce','mc','dfs'],{'fraction':.05}),
    'label50':(DEFAULT,['ce','mc','dfs'],{'fraction':.50}),
    'label100':(DEFAULT,['ce','mc','dfs'],{'fraction':1.}),
    'clean':(DEFAULT,['ce','mc','dfs'],{'noise':.5}),
    'noisy':(DEFAULT,['ce','mc','dfs'],{'noise':1.5}),
    'busy':(DEFAULT,['ce','mc','dfs'],{'objects':16,'minimum':10}),
    'frames24':(DEFAULT,['ce','mc','dfs'],{'frames':24}),
    'controls':(DEFAULT,['reverse','root','exact','local'],{'fixed':None,'grid':[1.]}),
    'strong': (DEFAULT,['triangle','mc','dfs','exact','all'],{'fixed':None,'grid':[10.]}),
    'weak': (DEFAULT,['mc','dfs','all'],{'fixed':None,'grid':[.1]}),
}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sets',nargs='+',default=list(SETS),choices=list(SETS))
    p.add_argument('--root',default='results')
    p.add_argument('--device',default='auto')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    defaults=sys.argv[:]
    for name in a.sets:
        seeds,methods,kw=SETS[name]
        # Start from the standard run.py configuration.
        sys.argv=[sys.argv[0]]
        opt=get_args()
        sys.argv=defaults
        opt.out=str(Path(a.root)/name)
        opt.fixed=str(Path(a.root)/'main'/'selection.json')
        opt.seeds=seeds
        opt.methods=methods
        opt.threads=a.threads
        opt.device=a.device
        vars(opt).update(kw)
        print('Running',name,flush=True)
        run(opt)


if __name__=='__main__':
    main()
