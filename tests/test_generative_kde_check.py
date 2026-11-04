import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_generative_kde_check import sample, tasks  # noqa: E402


def configuration():
    return json.loads((Path(__file__).parents[1] / "configs/generative_kde_check_round18_v1.json").read_text())


def test_frozen_matrix_has_unique_seeds():
    formal = tasks(configuration())
    assert len(formal) == 2 * 4 * 2 * 2000
    assert len({t["seed"] for t in formal}) == len(formal)


def test_mixture_sampler_matches_the_mixture_moments():
    model = dict(weights=np.array([.25, .75]), means=np.array([[0., 0.], [4., -2.]]),
                 chol=np.array([np.eye(2), np.linalg.cholesky([[2., .5], [.5, 1.]])]))
    draws = sample(model, 200000, np.random.default_rng(0))
    assert np.allclose(draws.mean(axis=0), [3., -1.5], atol=.02)
    # Within-component .75 * .5 plus between-component .25 * (-3 * 1.5) + .75 * (1 * -.5).
    assert np.isclose(np.cov(draws[:, 0], draws[:, 1])[0, 1], -1.125, atol=.03)
