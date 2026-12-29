"""Extra topology seeds and paired repetitions. Uses frozen synthetic weights."""
from series import SETS,REPEAT,DEFAULT,main

if __name__=='__main__':
    SETS.clear()
    for seed in range(501,505):
        SETS['sparse'+str(seed)]=(DEFAULT,['ce','mc','dfs'],dict(drop=.2,graph_seed=seed))
    SETS['extended']=(REPEAT,['triangle','all','exact'],{})
    SETS['exact1']=(REPEAT,['exact'],{'fixed':None,'grid':[1.]})
    main()
