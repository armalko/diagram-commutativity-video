"""Small deterministic checks with varying box counts, nonzero null and padding."""
import numpy as np
from commtrack.graphs import FrameGraph
from basis import split_only
from votes import votes
from lu_transfer.transfer import votes_for,Adjusted

def main():
    rng = np.random.default_rng(712)
    counts = [0]+rng.integers(1,6,96).tolist()
    counts[25] = 0
    M = max(counts)
    base = {}
    def prob(rows,cols):
        p = rng.random((rows,cols+1),dtype=np.float32)
        return p/p.sum(1,keepdims=True)
    for t in range(2,len(counts)):
        n = counts[t]
        fw = np.full((48,M,n+1),np.nan,np.float32)
        bw = np.full((n,48,M+1),np.nan,np.float32)
        for lag in range(1,min(t,48)):
            m = counts[t-lag]
            fw[-lag-1,:m] = prob(m,n)
            bw[:,-lag-1,:m+1] = prob(n,m)
            bw[:,-lag-1,m+1:] = 0
        base[t] = (np.arange(t-47,t+1),fw,bw,n)
    def raw(s,t):
        return (base[t][1][s-t-1,:counts[s],1:] if s<t
                else base[s][2][:,t-s-1,1:counts[t]+1])
    def check_shape(v,fixed):
        assert np.isfinite(v).all() and np.min(v)>=0
        obj = Adjusted(base,counts,v,fixed=fixed)
        for t in (10,28,52,60,91):
            for i in range(1,min(48,t)):
                m = counts[t-i]
                _,fw,bw,_ = obj[t]
                for p in [fw[-1-i,:m],bw[:,-1-i,:m+1]]:
                    np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
            if fixed is True:
                np.testing.assert_equal(obj[t][1][:,:,0],base[t][1][:,:,0])
                np.testing.assert_equal(obj[t][2][:,:,0],base[t][2][:,:,0])
    g = FrameGraph()
    for step in (1,4):
        v = votes_for(base,counts,'split','235',step)
        check_shape(v,False)
        check_shape(v,True)
        for direction in (0,1):
            ts = np.arange(16)*step+1
            if direction:
                ts = ts[::-1]
            sample = np.zeros((1,g.E,M,M+1),np.float32)
            for e,(i,j) in enumerate(g.edges):
                p = raw(ts[i],ts[j])
                sample[0,e,:len(p),:p.shape[1]] = p
            expected = votes(sample,g,split_only(g))[0]
            for e,(i,j) in enumerate(g.edges):
                if min(ts[i],ts[j])<1+8*step: # covered exactly once in this sequence
                    np.testing.assert_allclose(v[max(ts[i],ts[j]),step*(j-i),direction],expected[0,e,:,:M],atol=1e-6)
    for name in ('bridge','local','revbridge','revlocal'):
        v = votes_for(base,counts,name,'')
        reverse = name.startswith('rev')
        check_shape(v,'absorbing' if reverse else False)
        for s,t in [(6,11),(18,37),(43,82),(42,60)]:
            for direction in (0,1):
                a,b = (s,t) if direction==0 else (t,s)
                step = 2 if direction==0 else -2
                paths = []
                for i in range(3):
                    for j in range(3):
                        if i+j==0 or ('local' in name and i+j!=1):
                            continue
                        h = raw(a-i*step,b+j*step)
                        for u in range(i,0,-1):
                            x,y = a-u*step,a-(u-1)*step
                            h = (raw(y,x) if reverse else raw(x,y).T)@h
                        for u in range(j,0,-1):
                            x,y = b+(u-1)*step,b+u*step
                            h = h@(raw(y,x) if reverse else raw(x,y).T)
                        paths.append(h)
                np.testing.assert_allclose(v[t,t-s,direction,:counts[a],:counts[b]],np.mean(paths,axis=0),atol=1e-6)
    print('Forward, reverse, lag indexing, padding, no-match and path checks passed.')

if __name__=='__main__':
    main()
