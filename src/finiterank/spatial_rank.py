"""Public abstention-consistent symmetric leave-one-catalog-out spatial rank API.

Exact integer-ratio rank interval and three-valued decision utilities in this module
depend strictly on the Python standard library so offline index and integer-rule checks
run without NumPy or SciPy. Numerical scoring and ranking import NumPy lazily.
Catalog scorers accept dense 2D arrays and SciPy sparse matrices and arrays.
"""

from collections import Counter
from decimal import Decimal
from fractions import Fraction
import math
import numbers
from sys import float_info


def _to_rational(value):
    """Convert a finite numeric or string cutoff/bound to an exact Fraction.

    Floats are parsed via their shortest decimal representation (str(float(value))) so
    decimal nominal cutoffs such as 0.025 and 0.05 map to Fraction(1, 40) and
    Fraction(1, 20) rather than binary IEEE-754 approximations.
    """
    if isinstance(value, bool):
        raise TypeError("Boolean values are not valid rational bounds or cutoffs")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, numbers.Integral):
        return Fraction(int(value), 1)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Decimal cutoff or bound must be finite")
        return Fraction(value)
    if isinstance(value, numbers.Real):
        as_float = float(value)
        if not math.isfinite(as_float):
            raise ValueError("Cutoff or bound must be finite")
        return Fraction(str(as_float))
    if isinstance(value, str):
        return Fraction(value.strip())
    raise TypeError(f"Unsupported rational value type: {type(value).__name__}")


def _intervals_from_counts(below, ties, stratum_n):
    """Exact lower- and upper-tail rank intervals from integer rank counts (b, e, m)."""
    if any(isinstance(v, bool) or not isinstance(v, numbers.Integral) for v in (below, ties, stratum_n)):
        raise TypeError("Rank counts below, ties, and stratum_n must be integers")
    b, e, m = int(below), int(ties), int(stratum_n)
    if m < 0 or b < 0 or e < 0 or b + e > m:
        raise ValueError(f"Invalid rank counts: below={b}, ties={e}, stratum_n={m}")
    if m == 0:
        return None, None
    denom = m + 1
    low = (Fraction(b, denom), Fraction(b + e + 1, denom))
    high = (Fraction(m - b - e, denom), Fraction(m - b + 1, denom))
    return low, high


def _parse_interval_pair(raw, name):
    try:
        items = list(raw)
    except TypeError as exc:
        raise TypeError(f"{name} must be a 2-element sequence") from exc
    if len(items) != 2:
        raise ValueError(f"{name} must have length 2, got {len(items)}")
    lo, hi = _to_rational(items[0]), _to_rational(items[1])
    if lo < 0 or hi > 1 or lo > hi:
        raise ValueError(f"Invalid interval {name}=({lo}, {hi}); expected 0 <= lo <= hi <= 1")
    return lo, hi


def _extract_exact_intervals(rank):
    if rank is None or rank.get("empty_stratum"):
        return None, None
    if {"below", "ties", "stratum_n"}.issubset(rank):
        return _intervals_from_counts(rank["below"], rank["ties"], rank["stratum_n"])
    if {"b", "e", "m"}.issubset(rank):
        return _intervals_from_counts(rank["b"], rank["e"], rank["m"])
    low_exact = rank.get("low_interval_exact")
    high_exact = rank.get("high_interval_exact")
    if low_exact is not None:
        low = _parse_interval_pair(low_exact, "low_interval_exact")
        comp_high = (1 - low[1], 1 - low[0])
        if high_exact is not None:
            high = _parse_interval_pair(high_exact, "high_interval_exact")
            if high != comp_high:
                raise ValueError(
                    f"high_interval_exact={high} is not complementary to low_interval_exact={low}"
                )
        else:
            high = comp_high
        return low, high
    low_raw = rank.get("low_interval")
    if low_raw is None:
        return None, None
    low = _parse_interval_pair(low_raw, "low_interval")
    comp_high = (1 - low[1], 1 - low[0])
    high_raw = rank.get("high_interval")
    if high_raw is not None:
        high = _parse_interval_pair(high_raw, "high_interval")
        if abs(float(high[0] - comp_high[0])) > 1e-12 or abs(float(high[1] - comp_high[1])) > 1e-12:
            raise ValueError(f"high_interval={high} is not complementary to low_interval={low}")
    return low, comp_high


def _extract_stratum_n(rank):
    """Extract stratum reference count m using the same precedence as _extract_exact_intervals."""
    if rank is None or rank.get("empty_stratum"):
        return 0
    if {"below", "ties", "stratum_n"}.issubset(rank):
        return int(rank["stratum_n"])
    if {"b", "e", "m"}.issubset(rank):
        return int(rank["m"])
    if "stratum_n" in rank and rank["stratum_n"] is not None:
        return int(rank["stratum_n"])
    if "m" in rank and rank["m"] is not None:
        return int(rank["m"])
    return None


def min_stratum_for_rejection(cutoff, *, two_sided=False, inclusive=True):
    """Minimum stratum reference count m required for a three-valued rejection at cutoff.

    When two_sided=True, cutoff is the per-tail level a in [0, 1/2]; otherwise cutoff is
    the one-sided level alpha in [0, 1]. Returns None when cutoff == 0.
    """
    cut = _to_rational(cutoff)
    upper_limit = Fraction(1, 2) if two_sided else Fraction(1, 1)
    if cut < 0 or cut > upper_limit:
        raise ValueError(f"Cutoff {cutoff!r} outside valid range [0, {upper_limit}]")
    if cut == 0:
        return None
    if two_sided and inclusive and cut == Fraction(1, 2):
        return 1
    if inclusive:
        # Need 1 / (m + 1) <= cut  <=>  m >= ceil(1 / cut) - 1
        num, den = cut.numerator, cut.denominator
        ceil_inv = (den + num - 1) // num
        return max(1, ceil_inv - 1)
    # Need 1 / (m + 1) < cut  <=>  m >= floor(1 / cut)
    return max(1, cut.denominator // cut.numerator)


def classify_three_valued(rank, cutoff, *, two_sided=False, inclusive=True):
    """Classify a rank record as 'reject', 'pass', or 'abstain' in exact arithmetic.

    Accepts stratified_rank outputs, archived {'b', 'e', 'm'} rank records (or None),
    or interval-only dictionaries. For exact rational rank boundaries, supply integer
    counts (which take precedence) or Fraction endpoints. Float-only endpoints
    are interpreted as their shortest decimal representations: float(1/3)
    is strictly less than Fraction(1, 3).
    """
    cut = _to_rational(cutoff)
    upper_limit = Fraction(1, 2) if two_sided else Fraction(1, 1)
    if cut < 0 or cut > upper_limit:
        raise ValueError(f"Cutoff {cutoff!r} outside valid range [0, {upper_limit}]")
    low, high = _extract_exact_intervals(rank)
    if low is None:
        return "abstain"
    l_minus, h_minus = low
    l_plus, h_plus = high
    if not two_sided:
        if inclusive:
            if h_minus <= cut:
                return "reject"
            return "pass" if l_minus > cut else "abstain"
        if h_minus < cut:
            return "reject"
        return "pass" if l_minus >= cut else "abstain"
    if inclusive:
        # At a = 1/2, every p in [0, 1] satisfies min(p, 1 - p) <= 1/2 identically.
        if cut == Fraction(1, 2) or h_minus <= cut or h_plus <= cut:
            return "reject"
        return "pass" if (l_minus > cut and l_plus > cut) else "abstain"
    if h_minus < cut or h_plus < cut:
        return "reject"
    return "pass" if (l_minus >= cut and l_plus >= cut) else "abstain"


def classify_abstention_cause(rank, cutoff, *, two_sided=False, inclusive=True):
    """Return empty_observation, empty_stratum, underpowered_stratum, or tie_or_straddle.

    Returns None when the rank record resolves to 'reject' or 'pass'.
    """
    verdict = classify_three_valued(rank, cutoff, two_sided=two_sided, inclusive=inclusive)
    if verdict != "abstain":
        return None
    if rank is not None and rank.get("abstain_reason") == "empty_observation":
        return "empty_observation"
    m = _extract_stratum_n(rank)
    if m == 0:
        return "empty_stratum"
    if m is None:
        return "tie_or_straddle"
    m_req = min_stratum_for_rejection(cutoff, two_sided=two_sided, inclusive=inclusive)
    if m_req is None or m < m_req:
        return "underpowered_stratum"
    return "tie_or_straddle"


def _integer_counts(values):
    """Validate counts before casting or accumulating sparse duplicate entries."""
    import numpy as np

    message = "catalog counts must be non-negative integers"
    if values.dtype.kind == "b":
        raise ValueError(f"{message}, not booleans")
    if values.dtype.kind in "iu":
        if np.any(values < 0):
            raise ValueError(message)
    elif values.dtype.kind == "f":
        if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError(message)
    else:
        raise ValueError(message)
    limit = np.iinfo(np.int64).max
    largest = int(values.max()) if values.size else 0
    if largest * values.size > limit and sum(map(int, values.flat)) > limit:
        raise OverflowError("total catalog count exceeds the signed 64-bit count capacity")
    return values.astype(np.int64, copy=False)


def _nonboolean_array(values, message):
    """Check for booleans before NumPy promotes mixed array-likes to numbers."""
    import numpy as np

    original = np.asarray(values, dtype=object) if not isinstance(values, np.ndarray) else values
    if original.dtype.kind == "b" or (
        original.dtype.kind == "O"
        and any(isinstance(value, (bool, np.bool_)) for value in original.flat)
    ):
        raise ValueError(message)
    return np.asarray(values)


def _prepare_count_matrix(catalogs):
    """Normalize a 2D non-negative count matrix (dense array-like or SciPy sparse)."""
    import numpy as np

    is_sparse = hasattr(catalogs, "tocsr")
    mat = catalogs if is_sparse else _nonboolean_array(
        catalogs, "catalog counts must be non-negative integers, not booleans"
    )
    if mat.ndim != 2 or min(mat.shape) < 1:
        raise ValueError(f"catalogs must be a non-empty 2D matrix, got shape {mat.shape}")
    if not is_sparse:
        return _integer_counts(mat), False

    # Inspect stored entries before COO-to-CSR conversion can merge duplicates.
    if mat.format == "csr" and mat.has_canonical_format:
        values = _integer_counts(mat.data)
        if values is not mat.data:
            mat = mat.copy()
            mat.data = values
        return mat, True
    coo = mat.tocoo(copy=True)
    coo.data = _integer_counts(coo.data)
    return coo.tocsr(), True


def _row_nonzeros(mat, is_sparse, i):
    if is_sparse:
        row_slice = slice(mat.indptr[i], mat.indptr[i + 1])
        return mat.indices[row_slice], mat.data[row_slice]
    import numpy as np

    row = mat[i]
    indices = np.flatnonzero(row)
    return indices, row[indices]


def size_bins(sizes, m_min):
    """Multiset-determined Mondrian size bins (lazy NumPy import).

    Sweep positive catalog sizes upward and close each bin once it holds at least m_min
    nonempty items (merging any short trailing bin into the previous one).
    """
    import numpy as np

    if isinstance(m_min, bool) or not isinstance(m_min, numbers.Integral) or int(m_min) < 1:
        raise ValueError("size_bins needs an integer m_min >= 1")
    m_min = int(m_min)
    sizes = _nonboolean_array(sizes, "sizes must be positive integers, not booleans")
    values, counts = np.unique(sizes.astype(np.int64, copy=False), return_counts=True)
    if len(values) == 0 or np.any(values <= 0):
        raise ValueError("size_bins needs m_min >= 1 and positive sizes")
    ids, acc, cur = np.empty(len(values), dtype=np.int64), 0, 0
    for i, c in enumerate(counts):
        ids[i] = cur
        acc += c
        if acc >= m_min:
            cur, acc = cur + 1, 0
    if acc and cur > 0:
        ids[ids == cur] = cur - 1
    return dict(zip(values.tolist(), ids.tolist()))


def loo_scores(catalogs, tau=1.0):
    """Return smoothed leave-one-out mean log scores and exact catalog sizes.

    The non-negative integer counts may be dense or SciPy sparse. Empty catalogs
    have score None. The positive total Dirichlet pseudocount tau is spread evenly
    across cells as alpha = tau / n_cells. Computing each term as
    log((other_j + alpha) / denom) from an exact ratio before rounding, then
    returning the term directly when it is the only distinct term, preserves
    exact algebraic ties for single-cell and uniform-over-support catalogs
    (all occupied cells have equal leave-one-out probability) with normal-range
    probabilities. Subnormal probabilities use a log-space fallback.
    For general multi-cell catalogs, sorting each row's occupied pairs gives
    column-permutation-equivariant IEEE-754 float64 scores. Distinct irrational
    log sums are subject to rounding, and general algebraic ties are not certified.
    """
    import numpy as np

    if isinstance(tau, bool) or not isinstance(tau, numbers.Real) or not math.isfinite(float(tau)) or float(tau) <= 0.0:
        raise ValueError("tau must be a finite strictly positive number")
    tau = float(tau)
    mat, is_sparse = _prepare_count_matrix(catalogs)
    total = np.asarray(mat.sum(axis=0)).ravel()
    sizes = np.asarray(mat.sum(axis=1)).ravel()
    total_events = int(sizes.sum())
    cells = mat.shape[1]
    # Form the per-cell probability with one rounded division. Express the
    # float tau as an integer ratio so equal probabilities with different
    # numerators and denominators round to the same value.
    tau_num, tau_den = tau.as_integer_ratio()
    cell_scale = tau_den * cells
    scaled_tau = tau_num * cells
    log_cell_prior = math.log(tau) - math.log(cells)
    scores = [None] * len(sizes)
    for i in np.flatnonzero(sizes):
        indices, vals = _row_nonzeros(mat, is_sparse, i)
        pairs = sorted(zip(vals.tolist(), (total[indices] - vals).tolist()))
        size = int(sizes[i])
        remaining = total_events - size
        denom = remaining * cell_scale + scaled_tau
        terms = []
        for count, other in pairs:
            if count == 0:
                continue
            probability = (other * cell_scale + tau_num) / denom
            if probability >= float_info.min:
                term = math.log(probability)
            else:
                # Avoid taking the logarithm of a rounded subnormal or zero.
                log_numerator = math.log(other + tau / cells) if other else log_cell_prior
                term = log_numerator - math.log(remaining + tau)
            terms.append((count, term))
        first = terms[0][1]
        # A weighted average of a constant is that constant for any catalog size.
        scores[i] = (first if all(term == first for _, term in terms)
                     else math.fsum(count * term for count, term in terms) / size)
    return scores, sizes


def loo_brier_scores(catalogs, *, return_exact=False):
    """Return bounded negative LOO Brier scores and exact catalog sizes.

    Empty catalogs have score None. A sole nonempty catalog has score NaN because
    its leave-one-out reference is empty. Three-valued ranking abstains for it.
    The default returns float scores. With return_exact=True, each defined score
    is a Fraction, preserving algebraic ordering and ties in stratified_rank.
    Sparse scoring takes O(nnz + n_cells + n_catalogs) arithmetic operations.
    """
    import numpy as np

    mat, is_sparse = _prepare_count_matrix(catalogs)
    total = np.asarray(mat.sum(axis=0)).ravel()
    sizes = np.asarray(mat.sum(axis=1)).ravel()
    total_events = int(sizes.sum())
    sum_t2 = sum(t * t for t in total.tolist())
    scores = [None] * len(sizes)
    for i in np.flatnonzero(sizes):
        size = int(sizes[i])
        rem = total_events - size
        if not rem:
            scores[i] = math.nan
            continue
        indices, vals = _row_nonzeros(mat, is_sparse, i)
        overlap = sum(val * left for val, left in zip(vals.tolist(), (total[indices] - vals).tolist()))
        sum_d2 = sum(val * val for val in vals.tolist())
        sum_rem2 = sum_t2 - 2 * overlap - sum_d2
        numerator = 2 * overlap * rem - sum_rem2 * size
        denominator = size * rem * rem
        scores[i] = Fraction(numerator, denominator) if return_exact else numerator / denominator
    return scores, sizes


def _empty_rank(uniform, size, score, reason):
    return dict(
        p=None,
        rank=uniform,
        observed_size=size,
        observed_score=score,
        stratum_n=0,
        below=0,
        ties=0,
        empty_stratum=True,
        abstain_reason=reason,
        low_interval=(0.0, 1.0),
        high_interval=(0.0, 1.0),
        low_interval_exact=None,
        high_interval_exact=None,
    )


def _finite_score(score):
    import numpy as np

    if isinstance(score, (bool, np.bool_)):
        raise ValueError("Scores must be numeric, not booleans")
    if isinstance(score, Decimal):
        return score.is_finite()
    if isinstance(score, numbers.Rational):
        return True
    if isinstance(score, numbers.Real):
        # NumPy floating scalars can have a wider range than Python float.
        return bool(np.isfinite(score))
    return score is not None and not isinstance(score, (str, bytes, complex))


def _uniform_fraction(value):
    """Validate a numeric draw before rounding it for display."""
    import numpy as np

    if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
        raise TypeError("uniform must be a real number in [0, 1]")
    try:
        draw = Fraction(str(value)) if isinstance(value, np.longdouble) else _to_rational(value)
    except ValueError as exc:
        raise ValueError("uniform must be finite and lie in [0, 1]") from exc
    if not 0 <= draw <= 1:
        raise ValueError(f"uniform must lie in [0, 1], got {value!r}")
    return draw


def stratified_rank(scores, sizes, uniform, m_min=None, *, hybrid_exact_max=None,
                    feasibility_cutoff=None, two_sided=False, inclusive=True):
    """Randomized rank of the last catalog among nonempty references in its size stratum.

    Stratum modes
    -------------
    - m_min=None (default): pooled ranking over all nonempty references.
    - m_min=1: exact-count ranking matching the observation's event count n_o.
    - m_min>1 (e.g., 100): multiset-determined Mondrian size bins of >= m_min items.
    - hybrid_exact_max (e.g., 2): exact strata for n <= hybrid_exact_max, and Mondrian
      bins of >= m_min items (m_min >= 2; hybrid_exact_max=2, m_min=100 is the paper's
      Mondrian-binned hybrid rule) or one pooled bin (m_min=None) for n > hybrid_exact_max.

    - feasibility_cutoff: size-multiset bins at the exact decision feasibility threshold.
      two_sided and inclusive specify the decision rule used to construct these bins.

    An empty observation or reference stratum returns p=None and empty_stratum=True, matching
    Section 4 of the paper. Lower- and upper-tail intervals are computed directly from
    integer counts (b, e, m) with denominator m + 1. Finite scores are compared
    directly so exact numeric types such as Fraction retain their tie order.
    Supply a real uniform draw (including Decimal or Fraction) in [0, 1].
    The randomized lower-tail p-value is returned as a Fraction (p_exact)
    and as a float (p) when the rank is defined. For a three-valued decision,
    use the rank intervals.
    When the observation is positive-size, every positive-size catalog must
    have a score other than None.
    """
    import numpy as np

    u_rat = _uniform_fraction(uniform)

    scores_seq = list(scores)
    if any(isinstance(score, (bool, np.bool_)) for score in scores_seq):
        raise ValueError("Scores must be numeric, not booleans")
    sizes_arr = _nonboolean_array(sizes, "sizes must be non-negative integers, not booleans").ravel()
    if len(scores_seq) == 0 or len(scores_seq) != len(sizes_arr):
        raise ValueError("scores and sizes must have the same non-zero length")
    if sizes_arr.dtype.kind not in "iu":
        # Preserve callers that provide integral-valued floating sizes.
        if (sizes_arr.dtype.kind != "f" or not np.isfinite(sizes_arr).all()
                or np.any(sizes_arr != np.floor(sizes_arr))):
            raise ValueError("sizes must be non-negative integers")
    if np.any(sizes_arr < 0) or int(sizes_arr.max()) > np.iinfo(np.int64).max:
        raise ValueError("sizes must be non-negative integers")
    sizes_arr = sizes_arr.astype(np.int64, copy=False)

    if feasibility_cutoff is not None and (m_min is not None or hybrid_exact_max is not None):
        raise ValueError("feasibility_cutoff cannot be combined with m_min or hybrid_exact_max")

    observed_size = int(sizes_arr[-1])
    if observed_size == 0:
        return _empty_rank(float(u_rat), 0, None, "empty_observation")

    nonempty = sizes_arr > 0
    if any(scores_seq[i] is None for i in np.flatnonzero(nonempty)):
        raise ValueError("Scores must be finite for positive-size catalogs")
    keep = np.flatnonzero(nonempty[:-1])

    if feasibility_cutoff is not None:
        bins = feasibility_hybrid_bins(
            sizes_arr[nonempty], feasibility_cutoff, two_sided=two_sided, inclusive=inclusive)
        own = bins[int(sizes_arr[-1])]
        keep = keep[np.array([bins[int(sizes_arr[i])] == own for i in keep], dtype=bool)]
    elif hybrid_exact_max is not None:
        if isinstance(hybrid_exact_max, bool) or not isinstance(hybrid_exact_max, numbers.Integral) or int(hybrid_exact_max) < 1:
            raise ValueError("hybrid_exact_max must be an integer >= 1")
        if m_min is not None:
            if isinstance(m_min, bool) or not isinstance(m_min, numbers.Integral) or int(m_min) < 2:
                raise ValueError(
                    "In hybrid mode (hybrid_exact_max set), m_min must be None (pool n > hybrid_exact_max) "
                    "or an integer >= 2 (e.g., m_min=100 for Mondrian-binned hybrid); use m_min=1 with "
                    "hybrid_exact_max=None for exact-count ranking"
                )
        exact_cap = int(hybrid_exact_max)
        obs_size = int(sizes_arr[-1])
        if obs_size <= exact_cap:
            keep = keep[sizes_arr[keep] == obs_size]
        else:
            gt_mask = nonempty & (sizes_arr > exact_cap)
            if m_min is not None:
                bins = size_bins(sizes_arr[gt_mask], int(m_min))
                own = bins[obs_size]
                keep = keep[np.array([int(sizes_arr[i]) > exact_cap and bins[int(sizes_arr[i])] == own for i in keep], dtype=bool)]
            else:
                keep = keep[sizes_arr[keep] > exact_cap]
    elif m_min is not None:
        bins = size_bins(sizes_arr[nonempty], m_min)
        own = bins[int(sizes_arr[-1])]
        keep = keep[np.array([bins[int(sizes_arr[i])] == own for i in keep], dtype=bool)]

    stratum_n = len(keep)
    observed = scores_seq[-1]
    if stratum_n == 0:
        return _empty_rank(float(u_rat), observed_size, observed, "empty_stratum")
    ref = [scores_seq[i] for i in keep]
    if not _finite_score(observed) or not all(_finite_score(score) for score in ref):
        raise ValueError("Scores must be finite")
    below = sum(int(score < observed) for score in ref)
    ties = sum(int(score == observed) for score in ref)
    denom = stratum_n + 1
    p_exact = Fraction(below, denom) + u_rat * Fraction(ties + 1, denom)
    low_exact, high_exact = _intervals_from_counts(below, ties, stratum_n)
    return dict(
        p=float(p_exact),
        p_exact=p_exact,
        stratum_n=stratum_n,
        below=below,
        ties=ties,
        empty_stratum=False,
        low_interval_exact=low_exact,
        high_interval_exact=high_exact,
        low_interval=(float(low_exact[0]), float(low_exact[1])),
        high_interval=(float(high_exact[0]), float(high_exact[1])),
    )


def ecod_single_point_scores(fit_X, query_X):
    """Score each query as a separate one-row ECOD 2.0.5 batch against fit_X.

    Fit and query are finite 2D feature arrays. Higher scores are more anomalous.
    A column constant after augmentation contributes zero, its empirical tail
    probabilities both being one. This also lets all-constant features be retained.
    At extreme scales such as 1e-160 and 1e160, frexp/ldexp power-of-two scaling
    protects the mean and cubic moments. Score calibration and test rows with
    the same fit_X, then pass their scores to
    split_rank(cal_scores, test_scores) for fixed-scorer calibration.
    """
    import numpy as np

    fit = _nonboolean_array(fit_X, "ECOD requires numeric features, not booleans")
    query = _nonboolean_array(query_X, "ECOD requires numeric features, not booleans")
    fit = fit.astype(np.float64, copy=False)
    query = query.astype(np.float64, copy=False)
    if fit.ndim != 2 or min(fit.shape) == 0 or query.ndim != 2 or query.shape[1] != fit.shape[1]:
        raise ValueError("fit_X and query_X must be 2D with the same nonzero feature count and nonempty fit_X")
    if not np.isfinite(fit).all() or not np.isfinite(query).all():
        raise ValueError("ECOD requires finite feature values")

    n, d = fit.shape
    log_tail = -np.log(np.linspace(1.0 / (n + 1), 1.0, n + 1))
    scores = np.empty_like(query, order="C")
    if not len(query):
        return scores.sum(axis=1)
    for j in range(d):
        fit_col, values = fit[:, j], query[:, j]
        ordered = np.sort(fit_col)
        left = log_tail[np.searchsorted(ordered, values, side="right")]
        right = log_tail[n - np.searchsorted(ordered, values, side="left")]
        scores[:, j] = np.maximum(left, right)

        # Only exactly zero skew can increase max(left, right) to left + right.
        # Use an O(1) update to screen for cancellation, then recompute once per
        # distinct ambiguous value with the same population moment as PyOD.
        interior = (left > 0) & (right > 0)
        if not interior.any():
            continue
        interior_values = values[interior]
        magnitude = max(abs(ordered[0]), abs(ordered[-1]))
        _, exponent = math.frexp(magnitude)
        if not -300 <= exponent <= 300:
            # An exact power-of-two scale prevents overflow in the mean and
            # cubic moments without perturbing ordinary-scale PyOD parity.
            with np.errstate(under="ignore"):
                fit_col = np.ldexp(fit_col, -exponent)
                interior_values = np.ldexp(interior_values, -exponent)
        mean = fit_col.mean()
        centered = fit_col - mean
        c2 = np.sum(centered ** 2)
        c3 = np.sum(centered ** 3)
        delta = interior_values - mean
        m2 = c2 + n / (n + 1) * delta ** 2
        m3 = c3 - 3 / (n + 1) * delta * c2 + n * (n - 1) / (n + 1) ** 2 * delta ** 3
        near_zero = np.abs(m3) <= 1e-8 * m2 ** 1.5
        if not near_zero.any():
            continue
        ambiguous = np.zeros(len(query), dtype=bool)
        ambiguous[interior] = near_zero
        distinct, inverse = np.unique(interior_values[near_zero], return_inverse=True)
        is_zero = np.empty(len(distinct), dtype=bool)
        augmented = np.empty(n + 1)
        augmented[:-1] = fit_col
        # NumPy sums C-order multidimensional data along the sample axis in
        # sequence. Match that operation order for exact skewness-zero decisions.
        sum_moment = np.add.reduce if d == 1 else lambda v: np.add.accumulate(v)[-1]
        for i, value in enumerate(distinct):
            augmented[-1] = value
            z = augmented - sum_moment(augmented) / (n + 1)
            is_zero[i] = sum_moment(z * z * z) == 0
        scores[ambiguous, j] += np.minimum(left[ambiguous], right[ambiguous]) * is_zero[inverse]
    return scores.sum(axis=1)


def _split_score_array(scores):
    """Use float64 when conversion preserves every score, otherwise keep objects."""
    import numpy as np

    # Let object conversion preserve values before NumPy can infer a common dtype.
    values = np.asarray(scores, dtype=None if isinstance(scores, np.ndarray) else object)
    if values.ndim != 1:
        raise ValueError("cal_scores and test_scores must be 1D sequences")
    kind = values.dtype.kind
    if kind in "iu" and values.dtype.itemsize > 4 and values.size:
        # Beyond this range adjacent integers can collapse into a floating tie.
        if int(values.min()) < -(2**53) or int(values.max()) > 2**53:
            return values.astype(object)
    if kind == "b":
        raise ValueError("Scores must be numeric, not booleans")
    if kind in "iu" or (kind == "f" and values.dtype.itemsize <= 8):
        return values.astype(np.float64, copy=False)
    return values.astype(object, copy=False)


def split_rank(cal_scores, test_scores, *, alpha=0.05, lower_is_extreme=False, uniform=None):
    """Calibrate scores from a fixed inductive scorer using a conformal split rank.

    By default, use (1 + number at least as extreme) / (n_cal + 1), which
    is conservative under fit-conditional exchangeability. Lower scores are
    more extreme when lower_is_extreme is True. Both score inputs must be
    one-dimensional, and test_scores may be empty.

    With uniform, use (strict + uniform * (ties + 1)) / (n_cal + 1). Supply a
    scalar in [0, 1] or one value per test score. A continuous uniform draw
    independent of scores gives an exact marginal level alpha for each test
    point. The randomized result also includes p_conservative, the tuple of
    per-test Fraction endpoint pairs p_intervals_exact, the tuple p_values_exact
    of randomized Fraction p-values, and reject as an alias for rejected.
    Exact scores (such as Fraction and Decimal) preserve their comparison order.
    Randomization and decisions use exact rational arithmetic, interpreting
    ordinary floating draws and cutoffs via their shortest decimal representation.
    """
    import numpy as np

    alpha_q = _to_rational(alpha)
    if alpha_q < 0 or alpha_q > 1:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}")

    cal = _split_score_array(cal_scores)
    test = _split_score_array(test_scores)
    if cal.size == 0:
        raise ValueError("cal_scores must be non-empty")
    if cal.dtype.kind == "O" or test.dtype.kind == "O":
        cal, test = cal.astype(object, copy=False), test.astype(object, copy=False)
        finite = all(_finite_score(score) for scores in (cal, test) for score in scores)
    else:
        finite = np.isfinite(cal).all() and np.isfinite(test).all()
    if not finite:
        raise ValueError("cal_scores and test_scores must be finite")

    n_cal = int(cal.size)
    denom = n_cal + 1
    sorted_cal = np.sort(cal)
    if lower_is_extreme:
        ge_count = np.searchsorted(sorted_cal, test, side="right")
    else:
        ge_count = n_cal - np.searchsorted(sorted_cal, test, side="left")
    p_values = (1.0 + ge_count) / denom
    max_rank = (alpha_q.numerator * denom) // alpha_q.denominator
    rejected = (1 + ge_count) <= max_rank
    extra = {}
    if uniform is not None:
        draws = np.asarray(uniform, dtype=object)
        if draws.ndim != 0 and (draws.ndim != 1 or len(draws) != test.size):
            raise ValueError("uniform must be a scalar or a 1D array matching test_scores")

        def exact_draw(value):
            try:
                return _uniform_fraction(value)
            except TypeError as exc:
                raise ValueError(str(exc)) from exc

        if draws.ndim == 0:
            draws = [exact_draw(draws.item())] * test.size
        else:
            draws = [exact_draw(draw) for draw in draws]
        if lower_is_extreme:
            strict_count = np.searchsorted(sorted_cal, test, side="left")
        else:
            strict_count = n_cal - np.searchsorted(sorted_cal, test, side="right")
        intervals = tuple((Fraction(int(lo), denom), Fraction(1 + int(hi), denom))
                          for lo, hi in zip(strict_count, ge_count))
        exact_p = tuple(lo + draw * (hi - lo) for (lo, hi), draw in zip(intervals, draws))
        rejected = np.fromiter((p <= alpha_q for p in exact_p), dtype=bool, count=test.size)
        extra = dict(p_conservative=p_values, p_intervals_exact=intervals,
                     p_values_exact=exact_p, reject=rejected)
        p_values = np.fromiter(exact_p, dtype=float, count=test.size)
    return dict(
        p_values=p_values,
        rejected=rejected,
        reject_rate=float(np.mean(rejected)) if test.size else None,
        n_cal=n_cal,
        alpha=float(alpha_q),
        **extra,
    )


def catalog_singleton_diagnostics(catalogs):
    """Measure pre-deployment support omission from a 2D catalog-by-cell count bank.

    The catalog-average rates include empty catalogs as zero contributions.
    The corresponding conditional rates use only nonempty catalogs. The pooled
    event rate is a ratio of totals with zero assigned to an empty event pool.
    At least two catalogs are required. All rates refer to leave-one-out at
    bank size minus one. The warning flags
    observed support risk (positive singleton event mass), with no implication
    that its absence certifies coverage on a future catalog.
    """
    import numpy as np

    mat, is_sparse = _prepare_count_matrix(catalogs)
    n = mat.shape[0]
    if n < 2:
        raise ValueError("catalog_singleton_diagnostics requires at least 2 catalogs")
    sizes = np.asarray(mat.sum(axis=1)).ravel()
    if is_sparse:
        occupied = mat.data > 0
        occupancy = np.bincount(mat.indices[occupied], minlength=mat.shape[1])
        singletons = occupied & (occupancy[mat.indices] == 1)
        row_indices = np.repeat(np.arange(n), np.diff(mat.indptr))
        removed = np.zeros(n, dtype=np.int64)
        np.add.at(removed, row_indices[singletons], mat.data[singletons])
    else:
        occupancy = np.count_nonzero(mat, axis=0)
        removed = mat[:, occupancy == 1].sum(axis=1)
    nonempty = sizes > 0
    positive = int(nonempty.sum())
    total_events = int(sizes.sum())
    total_removed = int(removed.sum())
    invalid = int(np.count_nonzero(nonempty & (removed == sizes)))
    any_removed = int(np.count_nonzero(removed))
    sum_fractions = math.fsum(removed[nonempty] / sizes[nonempty])
    return dict(
        occupancy_counts=occupancy,
        catalog_sizes=sizes,
        singleton_events_per_catalog=removed,
        n_catalogs=n,
        n_nonempty=positive,
        reference_budget=n - 1,
        total_events=total_events,
        singleton_events=total_removed,
        rho_catalog=sum_fractions / n,
        rho_event=total_removed / total_events if total_events else 0.0,
        invalidity_rate=invalid / n,
        any_unsampled_rate=any_removed / n,
        rho_nonempty=sum_fractions / positive if positive else None,
        invalidity_rate_nonempty=invalid / positive if positive else None,
        any_unsampled_rate_nonempty=any_removed / positive if positive else None,
        budget_warning=bool(total_removed),
    )


def feasibility_hybrid_bins(sizes, cutoff, *, two_sided=False, inclusive=True):
    """Map positive counts to contiguous strata using only the size multiset.

    Frequent counts (multiplicity at least m_req + 1) start as singleton
    strata. Sweep each maximal deficient run from its largest count to its
    smallest, closing a block as soon as it reaches m_req + 1 items. Add a
    short remainder to its adjacent block. In a wholly short run, assign
    each count to its nearest bordering frequent count, breaking midpoint
    ties toward the smaller count. With two neighbors the midpoint splits
    the run into a left prefix and a right suffix, preserving contiguity in
    the sorted observed counts.

    Zero sizes are ignored. A zero cutoff uses exact-count bins. If the
    positive panel is too small for any feasible stratum, use one pooled bin.
    """
    required = min_stratum_for_rejection(cutoff, two_sided=two_sided, inclusive=inclusive)
    counts = Counter()
    for size in sizes:
        if isinstance(size, bool) or not isinstance(size, numbers.Integral) or size < 0:
            raise ValueError("catalog sizes must be non-negative integers")
        if size:
            counts[int(size)] += 1
    ordered = sorted(counts)
    if required is None:
        return {size: size for size in ordered}
    threshold = required + 1
    if sum(counts.values()) < threshold:
        return dict.fromkeys(ordered, 0)

    bins = {size: size for size in ordered if counts[size] >= threshold}
    start = 0
    while start < len(ordered):
        if counts[ordered[start]] >= threshold:
            start += 1
            continue
        stop = start + 1
        while stop < len(ordered) and counts[ordered[stop]] < threshold:
            stop += 1

        block_end = stop
        weight = 0
        anchor = None
        for index in range(stop - 1, start - 1, -1):
            weight += counts[ordered[index]]
            if weight >= threshold:
                anchor = ordered[block_end - 1]
                bins.update(dict.fromkeys(ordered[index:block_end], anchor))
                block_end = index
                weight = 0

        if block_end > start:
            if anchor is not None:
                bins.update(dict.fromkeys(ordered[start:block_end], anchor))
            elif start == 0:
                bins.update(dict.fromkeys(ordered[start:stop], ordered[stop]))
            elif stop == len(ordered):
                bins.update(dict.fromkeys(ordered[start:stop], ordered[start - 1]))
            else:
                left, right = ordered[start - 1], ordered[stop]
                for size in ordered[start:stop]:
                    bins[size] = left if size - left <= right - size else right
        start = stop
    return bins


def copod_single_point_scores(fit_X, query_X):
    """Score independent one-row augmentations using the PyOD 2.0.5 COPOD rule.

    Two-dimensional finite numeric inputs are required. Match PyOD's population
    skewness, mapping undefined skewness to zero as PyOD does. Float64 columns use sorted empirical
    tails and a vectorized centered-moment update. Near floating-point
    cancellation, or in other dtypes, recompute the affected moments in NumPy
    reduction order. The fast path is O((n_fit+n_query)*d*log(1+n_fit));
    the parity path costs O(n_fit*d) per ambiguous query row. The scorer
    mirrors PyOD 2.0.5's scipy.stats.skew behavior (ordinary-scale parity
    within 1e-12 in regression tests). Its moments can underflow or overflow
    at extreme magnitudes such as 1e-160, 1e160, or 1e308.
    """
    import numpy as np

    fit = _nonboolean_array(fit_X, "COPOD requires numeric features, not booleans")
    query = _nonboolean_array(query_X, "COPOD requires numeric features, not booleans")
    if fit.ndim != 2 or min(fit.shape) == 0 or query.ndim != 2 or query.shape[1] != fit.shape[1]:
        raise ValueError("fit_X and query_X must be 2D with the same nonzero feature count and nonempty fit_X")
    if fit.dtype.kind not in "iuf" or query.dtype.kind not in "iuf":
        raise ValueError("COPOD requires real numeric feature values")
    dtype = np.result_type(fit.dtype, query.dtype)
    fit = fit.astype(dtype, copy=False)
    query = query.astype(dtype, copy=False)
    if not np.isfinite(fit).all() or not np.isfinite(query).all():
        raise ValueError("COPOD requires finite feature values")

    n, d = fit.shape
    log_tail = -np.log(np.linspace(1.0 / (n + 1), 1.0, n + 1))
    left = np.empty(query.shape, dtype=np.float64)
    right = np.empty_like(left)
    signs = np.zeros_like(left)
    ambiguous = np.zeros(query.shape, dtype=bool)
    moment_dtype = dtype if dtype.kind == "f" else np.dtype(np.float64)
    resolution = np.finfo(moment_dtype).resolution
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        for j in range(d):
            col, values = fit[:, j], query[:, j]
            ordered = np.sort(col)
            left[:, j] = log_tail[np.searchsorted(ordered, values, side="right")]
            # Complement the strict lower count without negating integers.
            right[:, j] = log_tail[n - np.searchsorted(ordered, values, side="left")]
            if dtype != np.dtype(np.float64):
                ambiguous[:, j] = True
                continue

            mean = col.mean()
            z = col - mean
            sum2 = np.sum(z * z)
            sum3 = np.sum(z * z * z)
            delta = values - mean
            aug_mean = mean + delta / (n + 1)
            m2 = (sum2 + n / (n + 1) * delta**2) / (n + 1)
            m3 = (sum3 - 3 / (n + 1) * delta * sum2
                  + n * (n - 1) / (n + 1)**2 * delta**3) / (n + 1)
            scale = np.sqrt(m2)
            abs_coord = max(abs(col.min()), abs(col.max()))
            roundoff = 64 * (n + 1) * np.finfo(dtype).eps * (
                np.maximum(abs_coord, np.abs(values)) + scale)
            moment_scale = m2 * scale
            signs[:, j] = np.sign(m3)
            ambiguous[:, j] = (
                ~np.isfinite(moment_scale) | ~np.isfinite(m3)
                | (moment_scale < np.finfo(dtype).tiny)
                | (scale <= 2 * (resolution * np.abs(aug_mean) + roundoff))
                | (np.abs(m3) <= 64 * m2 * roundoff)
            )

        # PyOD's SciPy decorator moves the sample axis last before reducing.
        # Replay the original array layout because cancellation can make
        # strided, pairwise, and sequential means yield different signs.
        nonzero_tails = (left + right) > 0
        signs[~nonzero_tails] = 0
        for i in np.flatnonzero(np.any(ambiguous & nonzero_tails, axis=1)):
            augmented = np.concatenate((fit, query[i][None, :]), axis=0).T
            mean = augmented.mean(axis=-1, keepdims=True)
            centered = augmented - mean
            m2 = (centered**2).mean(axis=-1)
            # SciPy initializes the third-moment power with a C-order copy.
            cubes = centered.copy()**2
            cubes *= centered
            m3 = cubes.mean(axis=-1)
            degenerate = m2 <= (resolution * mean.ravel())**2
            coefficient = np.where(degenerate, np.nan, m3 / m2**1.5)
            signs[i] = np.sign(np.nan_to_num(coefficient))

    skew_tail = -left * np.sign(signs - 1) + right * np.sign(signs + 1)
    return np.maximum(skew_tail, (left + right) / 2).sum(axis=1)


__all__ = [
    "loo_scores",
    "loo_brier_scores",
    "size_bins",
    "stratified_rank",
    "split_rank",
    "ecod_single_point_scores",
    "copod_single_point_scores",
    "catalog_singleton_diagnostics",
    "feasibility_hybrid_bins",
    "classify_three_valued",
    "classify_abstention_cause",
    "min_stratum_for_rejection",
]
