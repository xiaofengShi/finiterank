"""Finite-ensemble score audits; the observed catalog is always the last LOO item."""

import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

from .catalog_calibration import probability_map, randomized_rank, spatial_scores


def _uniforms(uniforms, count):
    values = np.asarray(uniforms, dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all() or np.any((values < 0) | (values >= 1)):
        raise ValueError(f'uniforms must contain {count} values in [0, 1)')
    return values


def _rank_result(reference_scores, observed_score, uniform, reference_total):
    scores = np.asarray(reference_scores, dtype=float)
    observed = None if observed_score is None else float(observed_score)
    reason = ('empty_observation' if observed is None else
              'no_applicable_reference' if len(scores) == 0 else None)
    if reason is None and (not np.isfinite(observed) or not np.isfinite(scores).all()):
        raise ValueError('Scores must be finite when the rank is applicable')
    return dict(p=randomized_rank(scores, observed, uniform) if reason is None else None,
                valid=reason is None, reason=reason,
                calibration_scores=scores.tolist(), observed_score=observed,
                calibration_n=len(scores), reference_total=int(reference_total),
                excluded_reference=int(reference_total - len(scores)))


def _counts(value, name):
    counts = sparse.csr_matrix(value)
    counts.sum_duplicates()
    if counts.ndim != 2 or counts.shape[1] == 0 or not np.isfinite(counts.data).all():
        raise ValueError(f'{name} must be a finite 2D count matrix with at least one cell')
    if np.any(counts.data < 0) or np.any(counts.data != np.floor(counts.data)):
        raise ValueError(f'{name} must contain nonnegative integer counts')
    return counts


def spatial_ensemble_audit(a_counts, b_counts, observation, uniforms, pseudocount=1.0):
    """Audit catalog mean log cell probability; empty catalogs are inapplicable.

    Symmetric LOO uses every A and B catalog plus the observation, with one
    catalog held out at a time. Its rank is exchangeable when those catalogs
    share a distribution; nonempty-only scoring conditions on event count > 0.
    """
    a = _counts(a_counts, 'a_counts')
    b = _counts(b_counts, 'b_counts')
    obs = _counts(observation, 'observation')
    if a.shape[0] == 0:
        raise ValueError('A must contain at least one fitting catalog')
    if b.shape[1] != a.shape[1] or obs.shape != (1, a.shape[1]):
        raise ValueError('A, B, and observation must have the same cell count; observation has one row')
    if not np.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError('pseudocount must be finite and positive')
    u = _uniforms(uniforms, 4)
    density = probability_map(a, pseudocount)
    score_a, size_a = spatial_scores(a, density)
    score_b, size_b = spatial_scores(b, density)
    score_o, size_o = spatial_scores(obs, density)
    observed = float(score_o[0]) if size_o[0] else None
    pooled = sparse.vstack((a, b), format='csr')
    pooled_density = probability_map(pooled, pseudocount)
    score_pooled, size_pooled = spatial_scores(pooled, pooled_density)
    score_o_pooled, _ = spatial_scores(obs, pooled_density)

    catalogs = sparse.vstack((a, b, obs), format='csr')
    total = np.asarray(catalogs.sum(axis=0)).ravel().astype(float)
    sizes = np.asarray(catalogs.sum(axis=1)).ravel()
    total_events = total.sum()
    cell_prior = pseudocount / a.shape[1]
    loo_scores = []
    for i, size in enumerate(sizes):
        if size == 0:
            loo_scores.append(None)
            continue
        row = catalogs.getrow(i)
        log_numerator = np.log(total[row.indices] - row.data + cell_prior)
        loo_scores.append(float(np.dot(row.data, log_numerator) / size -
                                np.log(total_events - size + pseudocount)))
    symmetric_reference = [value for value in loo_scores[:-1] if value is not None]

    return dict(task='spatial', fit_n_a=a.shape[0], reference_n_b=b.shape[0],
                support=dict(cells=a.shape[1], pseudocount=float(pseudocount),
                             zero_a=int(np.count_nonzero(size_a == 0)),
                             zero_b=int(np.count_nonzero(size_b == 0)),
                             observed_events=int(size_o[0]),
                             condition='nonempty_catalogs_only'),
                reuse=_rank_result(score_a[size_a > 0], observed, u[0], a.shape[0]),
                independent=_rank_result(score_b[size_b > 0], observed, u[1], b.shape[0]),
                reuse_pooled=_rank_result(score_pooled[size_pooled > 0],
                                          float(score_o_pooled[0]) if size_o[0] else None,
                                          u[3], pooled.shape[0]),
                symmetric=dict(_rank_result(symmetric_reference, loo_scores[-1], u[2],
                                            catalogs.shape[0] - 1),
                               catalog_scores=loo_scores))


def _positive_bandwidth(bandwidth):
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError('bandwidth must be finite and positive')
    return float(bandwidth)


def _continuous_audit(a, b, observed, uniforms, kernel_matrix, normalizer, task, bandwidth):
    u = _uniforms(uniforms, 4)
    if len(a) == 0:
        raise ValueError('A must contain at least one fitting sample')
    pooled = np.concatenate((a, b, observed[None]), axis=0)
    kernels = kernel_matrix(pooled, bandwidth)
    fixed_a = logsumexp(kernels[:, :len(a)], axis=1) - np.log(len(a)) - normalizer
    fixed_pooled = logsumexp(kernels[:, :-1], axis=1) - np.log(len(pooled) - 1) - normalizer
    np.fill_diagonal(kernels, -np.inf)
    loo = logsumexp(kernels, axis=1) - np.log(len(pooled) - 1) - normalizer
    return dict(task=task, fit_n_a=len(a), reference_n_b=len(b),
                support=dict(bandwidth=bandwidth, condition='one_sample_per_catalog'),
                reuse=_rank_result(fixed_a[:len(a)], fixed_a[-1], u[0], len(a)),
                independent=_rank_result(fixed_a[len(a):-1], fixed_a[-1], u[1], len(b)),
                reuse_pooled=_rank_result(fixed_pooled[:-1], fixed_pooled[-1],
                                          u[3], len(pooled) - 1),
                symmetric=dict(_rank_result(loo[:-1], loo[-1], u[2], len(pooled) - 1),
                               catalog_scores=loo.tolist()))


def _reflected_kernels(values, bandwidth):
    minus = (values[:, None] - values[None, :]) / bandwidth
    plus = (values[:, None] + values[None, :]) / bandwidth
    return np.logaddexp(-0.5 * minus**2, -0.5 * plus**2)


def _marks(value, name):
    marks = np.asarray(value, dtype=float)
    if marks.ndim != 1 or not np.isfinite(marks).all() or np.any(marks < 0):
        raise ValueError(f'{name} must contain finite nonnegative scalar marks')
    return marks


def mark_ensemble_audit(a_marks, b_marks, observed_mark, uniforms, bandwidth):
    """Audit one nonnegative excess magnitude per catalog with reflected KDE."""
    a = _marks(a_marks, 'a_marks')
    b = _marks(b_marks, 'b_marks')
    obs = _marks([observed_mark], 'observed_mark')[0]
    h = _positive_bandwidth(bandwidth)
    return _continuous_audit(a, b, obs, uniforms, _reflected_kernels,
                             np.log(h) + 0.5 * np.log(2 * np.pi), 'nonnegative_mark', h)


def _vector_kernels(values, bandwidth):
    return -0.5 * cdist(values, values, metric='sqeuclidean') / bandwidth**2


def _vectors(value, name):
    vectors = np.asarray(value, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] == 0 or not np.isfinite(vectors).all():
        raise ValueError(f'{name} must be a finite 2D array with at least one feature')
    return vectors


def vector_ensemble_audit(a_vectors, b_vectors, observed_vector, uniforms, bandwidth):
    """Audit one R^d vector per catalog with an isotropic Gaussian KDE."""
    a = _vectors(a_vectors, 'a_vectors')
    b = _vectors(b_vectors, 'b_vectors')
    obs = np.asarray(observed_vector, dtype=float)
    if b.shape[1] != a.shape[1] or obs.shape != (a.shape[1],) or not np.isfinite(obs).all():
        raise ValueError('A, B, and observation must have the same finite feature dimension')
    h = _positive_bandwidth(bandwidth)
    return _continuous_audit(a, b, obs, uniforms, _vector_kernels,
                             a.shape[1] * (np.log(h) + 0.5 * np.log(2 * np.pi)),
                             'continuous_vector', h)


def fixed_density_rank(a_scores, b_scores, observed_score, uniforms):
    """Rank precomputed scores under a density fixed before drawing A and B."""
    a = np.asarray(a_scores, dtype=float)
    b = np.asarray(b_scores, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError('A and B scores must be one-dimensional')
    u = _uniforms(uniforms, 2)
    return dict(reuse=_rank_result(a, observed_score, u[0], len(a)),
                independent=_rank_result(b, observed_score, u[1], len(b)))


def fixed_exponential_audit(a_marks, b_marks, observed_mark, uniforms, rate):
    """True-density negative control for exponential nonnegative marks; no fit."""
    a = _marks(a_marks, 'a_marks')
    b = _marks(b_marks, 'b_marks')
    obs = _marks([observed_mark], 'observed_mark')[0]
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('rate must be finite and positive')
    score = lambda x: np.log(rate) - rate * x
    return dict(task='fixed_exponential', rate=float(rate),
                **fixed_density_rank(score(a), score(b), score(obs), uniforms))
