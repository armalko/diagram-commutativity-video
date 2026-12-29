"""Benchmark actual paired AdamW updates with explicit and compressed DFS losses."""
from pathlib import Path
import argparse
import gc
import time
import numpy as np
import torch
from commtrack.engine import Dataset, OptimizerRun, sync
from commtrack.graphs import FrameGraph
from commtrack.scenes import generate
from lag_loss import LagLoss
from run import csvout

def paired(n, device, batch, k, repetitions, block, warmup=5):
    g = FrameGraph(n)
    # A fixed set of clips lives on the device throughout measurement.
    scenes = generate("train", 64, frames=n, k=k, seed=8187 + n)
    d = Dataset(scenes, g, device, fraction=0.1)
    total = repetitions * block + warmup
    # The "ce" constructor only suppresses the expensive explicit planner.
    # Both runs take their loss from the plan assigned below, with weight one.
    a = OptimizerRun(d, "dfs", 11, 1., batch, total)
    b = OptimizerRun(d, "ce", 11, 1., batch, total)
    b.plan = LagLoss(n, device=device, parallel=True)
    runs = {"dfs": a, "parallel": b}
    assert a.init_hash == b.init_hash and torch.equal(a.order, b.order)
    assert a.plan.count == b.plan.count
    first = [r.step() for r in runs.values()]
    torch.testing.assert_close(*first, rtol=1e-4, atol=1e-6)
    grad_diff = 0.
    for x, y in zip(a.net.parameters(), b.net.parameters()):
        torch.testing.assert_close(x.grad, y.grad, rtol=1e-4, atol=2e-6)
        grad_diff = max(grad_diff, float((x.grad-y.grad).abs().max()))
    for r in runs.values():
        for _ in range(warmup-1):
            r.step()
    out = []
    for rep in range(repetitions):
        for name in (list(runs) if rep % 2 == 0 else list(runs)[::-1]):
            r = runs[name]
            sync(device)
            start = time.perf_counter()
            losses = [r.step() for _ in range(block)]
            sync(device)
            ms = (time.perf_counter()-start)*1000/block
            last = losses[-1].cpu().numpy()
            assert np.isfinite(last).all()
            out.append(dict(device=device, frames=n, batch=batch, k=k,
                      method=name, rep=rep, steps=block, warmup=warmup, ms=ms,
                      comparisons=r.plan.count, products=r.plan.mults,
                      last_ce=last[0], last_reg=last[1], last_total=last[2],
                      max_first_grad_diff=grad_diff))
    assert a.iter == b.iter == total
    t = [np.median([r["ms"] for r in out if r["method"]==m]) for m in runs]
    print(device,n, "ms", [round(float(x),3) for x in t],
          "speedup", round(t[0]/t[1],3), "first grad error", grad_diff,flush=True)
    return out

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", default=["cpu"])
    p.add_argument("--frames", nargs="+", type=int, default=[16,32,64,96,128])
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--block", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--k", type=int, default=12)
    args=p.parse_args()
    torch.set_num_threads(4)
    args.root.mkdir(exist_ok=True,parents=True)
    data=[]
    for device in args.devices:
        for n in args.frames:
            data += paired(n,device,args.batch,args.k,args.repeats,args.block)
            csvout(args.root/"training_timing.csv",data)
            gc.collect()
            if device=="mps":
                torch.mps.empty_cache()
