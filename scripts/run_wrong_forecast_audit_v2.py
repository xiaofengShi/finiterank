"""Wrong-forecast audit v2: displaced and over-sharp ETAS banks; v1 code is reused unchanged."""
import numpy as np
from scipy import sparse

import run_wrong_forecast_audit as base

V1_PERTURB = base.perturb
SHIFTS = {'shift_0.2': 2, 'shift_0.5': 5}
CACHE = {}


def shift_map(points, steps):
    """Cell reached by moving `steps` cells east and north; cells whose target leaves the grid stay put."""
    ij, _ = base.lattice(points)
    index = {tuple(v): n for n, v in enumerate(ij)}
    return np.array([index.get((i + steps, j + steps), n) for n, (i, j) in enumerate(ij)])


def sharpen_map(counts, near):
    """Cell with the largest bank-pooled count within each cell's box (lowest index on ties)."""
    pooled = np.asarray(sparse.csr_matrix(counts).sum(axis=0)).ravel()
    indptr, indices = near
    return np.array([indices[indptr[c] + np.argmax(pooled[indices[indptr[c]:indptr[c + 1]]])]
                     if indptr[c + 1] > indptr[c] else c for c in range(len(pooled))])


def move(counts, target):
    counts = sparse.csr_matrix(counts).tocoo()
    return sparse.csr_matrix((counts.data.astype(np.int64), (counts.row, target[counts.col])), shape=counts.shape)


def perturb(counts, kind, rng, cells, near):
    if kind in SHIFTS:
        points = base.STATE['points']
        if kind not in CACHE:
            CACHE[kind] = shift_map(points, SHIFTS[kind])
        return move(counts, CACHE[kind])
    if kind == 'sharpen_0.5':
        # One map per day from banks A and B pooled, so both banks carry the same wrong forecast.
        return move(counts, CACHE['sharpen_0.5'])
    return V1_PERTURB(counts, kind, rng, cells, near)


def init(protocol, region_index):
    V1_INIT(protocol, region_index)
    load = base.STATE['load_bank']

    def load_and_map(folder, expected, region):
        result = load(folder, expected, region)
        k = base.STATE['config']['k']
        CACHE['sharpen_0.5'] = sharpen_map(result[1][:2 * k], base.STATE['near']['box_0.5'])
        return result
    base.STATE['load_bank'] = load_and_map


V1_INIT = base.init
# Runs in the parent and, through spawn's re-import of the main module, in every worker.
base.perturb = perturb
base.init = init

if __name__ == '__main__':
    base.main()
