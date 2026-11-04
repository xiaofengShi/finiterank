import numpy as np

from quakerank import spatial_ensemble_audit


def test_public_import_returns_both_repairs():
    rng = np.random.default_rng(0)
    a, b = rng.poisson(0.5, size=(2, 16, 40))
    observed = rng.poisson(0.5, size=(1, 40))
    result = spatial_ensemble_audit(a, b, observed, uniforms=rng.random(4))
    assert 0 <= result['symmetric']['p'] <= 1
    assert 0 <= result['independent']['p'] <= 1
