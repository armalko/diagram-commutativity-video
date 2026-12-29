"""Fixed observed detections, generated before pairing. No images or networks required."""
from dataclasses import dataclass
import numpy as np

# Namespaces for a single fixed set of train/validation/test clips. Training seeds
# vary initial weights, mini-batches and path draws, NOT the underlying clips.
SPLITS = dict(train=30011, val=30029, test=30047, probe=30059,
              transfer=40087, challenge=40111, stress=50131)
APP = 4  # three colour-like channels and one continuous texture coordinate


@dataclass
class Scenes:
    features: np.ndarray  # [B, T, K, 2+APP], noisy xy + descriptor, padding zero
    identity: np.ndarray  # [B, T, K], -1 padding, used only for supervision/scoring
    born: np.ndarray      # [B, K], per latent identity
    end: np.ndarray       # [B, K], first absent frame after the track
    clean_xy: np.ndarray  # [B, T, K, 2] in latent order, never given to the model

    @property
    def valid(self):
        return self.identity >= 0

    def __len__(self):
        return self.features.shape[0]


def generate(split, n, frames=16, k=12, minimum=5, noise=1.0, turnover=0.50,
             seed=None, gap_probability=0.0):
    """Reflected trajectories on a unit square, with two crossing tracks.

    'gap_probability' is only for a diagnostic on temporary missing observations.
    Exact path equality is a ground-truth property when this probability is zero.
    Changing noise leaves latent paths and permutations unchanged.
    """
    if k < minimum or minimum < 2 or frames < 6 or not 0 <= turnover <= 1:
        raise ValueError("Require k >= minimum >= 2, frames >= 6 and turnover in [0,1]")
    rng = np.random.default_rng(SPLITS[split] if seed is None else seed)
    count = rng.integers(minimum, k+1, size=(n, 1))
    id_num = np.arange(k)[None, :]
    t = np.arange(frames)[None, :, None]
    born = np.where(rng.random((n,k)) < turnover,
                    rng.integers(1, frames//2+1, size=(n,k)), 0)
    first_exit = np.maximum(born+3, frames//2+1)
    end = np.where(rng.random((n,k)) < turnover,
                   rng.integers(first_exit, frames, size=(n,k)), frames)
    born[:, :2] = 0
    end[:, :2] = frames
    present = (id_num[:,None,:] < count[:,:,None]) & (t >= born[:,None]) & (t < end[:,None])
    # All active IDs are contiguous in time except in the optional gap stress test.
    drop = rng.random((n,frames,k)) < gap_probability
    drop[:, :, :2] = False
    present &= ~drop

    angles = rng.uniform(0, 2*np.pi, (n,k))
    vel = rng.uniform(0.016, 0.084, (n,k,1)) * np.stack([np.cos(angles), np.sin(angles)], -1)
    start = rng.uniform(0, 1, (n,k,2))
    # Two similar-looking objects meet at a random intermediate frame.
    contact = rng.integers(frames//3, 2*frames//3+1, (n,1,1))
    centre = rng.uniform(0.2,0.8,(n,1,2))
    vel[:,1] = -vel[:,0] + rng.normal(0,0.008,(n,2))
    start[:,:2] = centre - contact * vel[:,:2]
    clean_xy = 1.0 - np.abs((start[:,None] + t[...,None]*vel[:,None]) % 2.0 - 1.0)
    proto = rng.normal(0, 0.8, (n,k,APP))
    proto[:,1] = proto[:,0] + rng.normal(0,0.18,(n,APP))
    # Other look-alike pairs, independently of birth/death.
    for j in range(3,k,2):
        same = rng.random((n,1)) < .38
        proto[:,j] = np.where(same, proto[:,j-1] + rng.normal(0,.22,(n,APP)), proto[:,j])
    pos = clean_xy + rng.normal(0,0.023,(n,frames,k,2))*noise
    app = proto[:,None] + rng.normal(0,0.43,(n,frames,k,APP))*noise
    signal = np.concatenate((pos,app),-1).astype('float32')
    order = np.argsort(rng.random((n,frames,k)) + (~present)*2, axis=-1)
    live = np.take_along_axis(present, order, axis=2)
    inputs = np.take_along_axis(signal, order[...,None], axis=2) * live[...,None]
    return Scenes(inputs, np.where(live,order,-1).astype('int16'), born, end,
                  clean_xy.astype('float32'))


def truth(identity, edges):
    """Return target column indices. Last column k denotes absorption."""
    size = identity.shape[-1]
    s,t = np.asarray(edges).T
    a = identity[:,s]
    b = identity[:,t]
    eq = (a[...,None]==b[:,:,None,:]) & (a[...,None]>=0)
    return np.where(eq.any(-1), eq.argmax(-1), size).astype('int16')


def truth_matrices(identity, edges):
    """Hard maps padded with an absorbing state at index k."""
    cols = truth(identity, edges)
    k = identity.shape[-1]
    cols = np.concatenate((cols, np.full_like(cols[..., :1], k)), axis=-1)
    return np.eye(k+1, dtype='float32')[cols]


def label_mask(n, n_edges, fraction, seed=7127):
    """Nested, clip-balanced subsets of labelled frame pairs, fixed across methods."""
    rng = np.random.default_rng(seed)
    ranks = rng.random((n,n_edges)).argsort(axis=1).argsort(axis=1)
    quotas = np.floor(fraction*n_edges + rng.random((n,1))).astype(int)
    return ranks < quotas


def subset(scenes, ix):
    return Scenes(*(getattr(scenes,key)[ix] for key in Scenes.__dataclass_fields__))
