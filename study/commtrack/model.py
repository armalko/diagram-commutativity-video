"""Bipartite, permutation equivariant detection association on one or more frame pairs."""
import torch
from torch import nn


class PairGNN(nn.Module):
    """One round of edge -> node -> edge messages with competing neighbours.

    No ground-truth identity or time-of-birth inputs. An optional local-only
    ablation disables the target node messages and uses pointwise edge scores.
    """
    def __init__(self, width=24, local=False):
        super().__init__()
        self.local = local
        self.edge = nn.Sequential(nn.Linear(9, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU())
        self.key = nn.Linear(width, 1)
        self.source = nn.Linear(width, width, bias=False)
        self.target = nn.Linear(width, width, bias=False)
        self.read = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width,1))
        self.missing = nn.Sequential(nn.Linear(width+1, width), nn.SiLU(), nn.Linear(width,1))

    def forward(self, x, valid, src, dst, gap):
        # x [batch, frame, padded detection, feature]. gap [1, edge, 1, 1, 1].
        a = x.index_select(1,src)
        b = x.index_select(1,dst)
        active = valid.index_select(1,src)
        dest = valid.index_select(1,dst)
        good = active.unsqueeze(-1) & dest.unsqueeze(-2)
        delta = a.unsqueeze(-2) - b.unsqueeze(-3)
        xy = delta[...,:2].abs() / (0.05*gap + 0.05)
        appearance = delta[...,2:].abs()
        dist = xy.square().sum(-1,keepdim=True)
        visual = appearance.square().mean(-1,keepdim=True)
        features = torch.cat([xy, appearance, dist, visual, (gap/5).expand_as(dist)],dim=-1)
        h = self.edge(features)
        affinity = self.key(h).squeeze(-1).masked_fill(~good,-1e4)
        # Each detection receives a weighted sum of pair messages incident to it.
        # Uniform softmax on completely padded rows is masked back to zero.
        out = affinity.softmax(-1) * good
        row = (out.unsqueeze(-1) * h).sum(-2)
        if self.local:
            score = self.read(h).squeeze(-1) + affinity
        else:
            incoming = affinity.softmax(-2) * good
            col = (incoming.unsqueeze(-1) * h).sum(-3)
            h2 = h + self.source(row).unsqueeze(-2) + self.target(col).unsqueeze(-3)
            score = self.read(h2).squeeze(-1) + affinity
        miss = self.missing(torch.cat([row, (gap.squeeze(-1)/5).expand_as(row[...,:1])], -1))
        return torch.cat([score.masked_fill(~good, -1e4), miss], -1)


def kernels(logits):
    """Each valid row is a probability, padding and lost objects go to bottom."""
    p = logits.softmax(-1)
    bottom = torch.zeros_like(p[..., :1, :])
    bottom[..., -1] = 1.
    return torch.cat([p,bottom], dim=-2)


def supervision(logits, truth, active, mask):
    weight = active & mask.unsqueeze(-1)
    nll = -logits.log_softmax(-1).gather(-1, truth.unsqueeze(-1)).squeeze(-1)
    return (weight*nll).sum() / weight.sum().clamp_min(1)
