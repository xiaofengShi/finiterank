from pathlib import Path
import sys

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_wrong_forecast_audit import blocks, neighbours, perturb  # noqa: E402


def grid(nx=12, ny=9):
    x, y = np.meshgrid(np.arange(nx) * .1 - 120.05, np.arange(ny) * .1 + 35.05, indexing="ij")
    return np.column_stack([x.ravel(), y.ravel()])


def test_neighbours_are_within_the_box_and_include_the_cell():
    points = grid()
    indptr, indices = neighbours(points, .2)
    for cell in range(len(points)):
        near = indices[indptr[cell]:indptr[cell + 1]]
        assert cell in near
        assert np.all(np.abs(points[near] - points[cell]).max(axis=1) <= .2 + 1e-9)
    assert np.diff(indptr).max() == 25 and np.diff(indptr).min() == 9


def test_perturbation_keeps_catalog_sizes_and_stays_in_the_box():
    points = grid()
    near = {"box_0.2": neighbours(points, .2)}
    rng = np.random.default_rng(0)
    counts = sparse.csr_matrix(rng.poisson(.3, size=(40, len(points))))
    for kind in ["box_0.2", "uniform"]:
        moved = perturb(counts, kind, np.random.default_rng(1), len(points), near)
        assert np.array_equal(np.asarray(moved.sum(axis=1)).ravel(), np.asarray(counts.sum(axis=1)).ravel())
    single = sparse.csr_matrix(([3], ([0], [50])), shape=(1, len(points)))
    moved = perturb(single, "box_0.2", np.random.default_rng(2), len(points), near)
    assert np.all(np.abs(points[moved.indices] - points[50]).max(axis=1) <= .2 + 1e-9)


def test_blocks_partition_the_cells():
    to_block = blocks(grid(), .5)
    assert np.array_equal(np.asarray(to_block.sum(axis=1)).ravel(), np.ones(to_block.shape[0]))
    assert to_block.shape[1] == 3 * 2


def test_v2_shift_and_sharpen_maps():
    from run_wrong_forecast_audit_v2 import move, sharpen_map, shift_map
    points = grid()
    target = shift_map(points, 2)
    inside = np.abs(points[target] - points - .2).max(axis=1) < 1e-9
    stayed = target == np.arange(len(points))
    assert np.all(inside | stayed) and inside.sum() == 10 * 7
    counts = sparse.csr_matrix(([5, 1, 1], ([0, 1, 1], [50, 51, 3])), shape=(2, len(points)))
    to_mode = sharpen_map(counts, neighbours(points, .2))
    assert to_mode[51] == 50 and to_mode[50] == 50
    moved = move(counts, to_mode)
    assert np.array_equal(np.asarray(moved.sum(axis=1)).ravel(), [5, 2])
