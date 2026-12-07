"""Public abstention-consistent symmetric leave-one-catalog-out spatial rank API.

Exact integer-ratio rank interval and three-valued decision utilities in this module
depend strictly on the Python standard library so offline index and integer-rule checks
run without NumPy or SciPy. Numerical scoring and stratified or split-conformal ranking
lazily import NumPy inside the corresponding functions and accept both dense 2D arrays
and SciPy sparse matrices.
"""

from decimal import Decimal
from fractions import Fraction
import math
import numbers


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
    else:
        high = comp_high
    return low, high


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
    or interval-only dictionaries. Integer counts always take precedence over floating intervals.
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
    """Decompose three-valued abstention into empty_stratum, underpowered_stratum, or tie_or_straddle.

    Returns None when the rank record resolves to 'reject' or 'pass'.
    """
    verdict = classify_three_valued(rank, cutoff, two_sided=two_sided, inclusive=inclusive)
    if verdict != "abstain":
        return None
    m = _extract_stratum_n(rank)
    if m == 0:
        return "empty_stratum"
    if m is None:
        return "tie_or_straddle"
    m_req = min_stratum_for_rejection(cutoff, two_sided=two_sided, inclusive=inclusive)
    if m_req is None or m < m_req:
        return "underpowered_stratum"
    return "tie_or_straddle"


def _prepare_count_matrix(catalogs):
    """Normalize a 2D non-negative count matrix (dense array-like or SciPy sparse)."""
    import numpy as np

    if hasattr(catalogs, "tocsr"):
        mat = catalogs.tocsr(copy=False)
        if not mat.has_canonical_format or mat.nnz != int(np.count_nonzero(mat.data)):
            mat = mat.copy()
            mat.sum_duplicates()
            mat.eliminate_zeros()
        if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
            raise ValueError(f"catalogs must be a non-empty 2D matrix, got shape {mat.shape}")
        if mat.nnz and (not np.all(np.isfinite(mat.data)) or np.any(mat.data < 0)):
            raise ValueError("catalogs counts must be finite and non-negative")
        return mat, True

    arr = np.asarray(catalogs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"catalogs must be a non-empty 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("catalogs counts must be finite and non-negative")
    return arr, False


def size_bins(sizes, m_min):
    """Multiset-determined Mondrian size bins (lazy NumPy import).

    Sweep positive catalog sizes upward and close each bin once it holds at least m_min
    nonempty items (merging any short trailing bin into the previous one).
    """
    import numpy as np

    if isinstance(m_min, bool) or not isinstance(m_min, numbers.Integral) or int(m_min) < 1:
        raise ValueError("size_bins needs an integer m_min >= 1")
    m_min = int(m_min)
    values, counts = np.unique(np.asarray(sizes, dtype=np.int64), return_counts=True)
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
    """Leave-one-catalog-out smoothed log score in O(nnz) time (lazy NumPy import).

    Parameters
    ----------
    catalogs : 2D array-like or SciPy sparse matrix of shape (n_catalogs, n_cells)
        Non-negative event count matrix with the observed catalog stacked alongside
        simulated reference catalogs. Sparse inputs are canonicalized (CSR, merged
        duplicates, explicit zeros removed).
    tau : float, default=1.0
        Strictly positive total Dirichlet pseudocount distributed uniformly as tau / J.

    Returns
    -------
    scores : list[float | None]
        Leave-one-catalog-out smoothed mean log score per catalog (None if empty).
    sizes : numpy.ndarray
        Total event count per catalog.
    """
    import numpy as np

    if isinstance(tau, bool) or not isinstance(tau, numbers.Real) or not math.isfinite(float(tau)) or float(tau) <= 0.0:
        raise ValueError("tau must be a finite strictly positive number")
    tau = float(tau)
    mat, is_sparse = _prepare_count_matrix(catalogs)
    total = np.asarray(mat.sum(axis=0)).ravel().astype(float)
    sizes = np.asarray(mat.sum(axis=1)).ravel()
    total_events = float(total.sum())
    cell_prior = tau / mat.shape[1]
    scores = []
    if is_sparse:
        for i, size in enumerate(sizes):
            if size == 0:
                scores.append(None)
                continue
            row = mat.getrow(i)
            log_numerator = np.log(total[row.indices] - row.data + cell_prior)
            scores.append(
                float(np.dot(row.data, log_numerator) / size - np.log(total_events - size + tau))
            )
    else:
        for i, size in enumerate(sizes):
            if size == 0:
                scores.append(None)
                continue
            row = mat[i]
            nz = np.flatnonzero(row)
            vals = row[nz]
            log_numerator = np.log(total[nz] - vals + cell_prior)
            scores.append(
                float(np.dot(vals, log_numerator) / size - np.log(total_events - size + tau))
            )
    return scores, sizes


def loo_brier_scores(catalogs):
    """Bounded strictly proper leave-one-catalog-out negative Brier score (tau=0, O(nnz)).

    Scores each nonempty catalog d against the raw leave-one-catalog-out empirical
    distribution q^{(-d)} = (T - d) / (M_tot - n_d) via
        S_Brier(d) = (2 / n_d) * sum_j d_j q_j^{(-d)} - sum_j (q_j^{(-d)})^2,
    which requires no smoothing hyperparameter tau and stays bounded in [-1, 1] (higher is
    better, matching loo_scores). Accepts dense 2D arrays or SciPy sparse matrices.
    """
    import numpy as np

    mat, is_sparse = _prepare_count_matrix(catalogs)
    total = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
    sizes = np.asarray(mat.sum(axis=1)).ravel()
    total_events = float(total.sum())
    sum_t2 = float(np.dot(total, total))
    scores = [None] * len(sizes)
    for i in np.flatnonzero(sizes):
        n = float(sizes[i])
        rem = total_events - n
        if rem <= 0.0:
            scores[i] = 0.0
            continue
        if is_sparse:
            sl = slice(mat.indptr[i], mat.indptr[i + 1])
            idx = mat.indices[sl]
            vals = mat.data[sl].astype(np.float64)
        else:
            row = mat[i]
            idx = np.flatnonzero(row)
            vals = row[idx].astype(np.float64)
        t_sub = total[idx]
        q_sub = (t_sub - vals) / rem
        sum_rem2 = sum_t2 - float(np.dot(2.0 * t_sub - vals, vals))
        norm_q2 = sum_rem2 / (rem * rem)
        scores[i] = float(2.0 * np.dot(vals, q_sub) / n - norm_q2)
    return scores, sizes


def stratified_rank(scores, sizes, uniform, m_min=None, *, hybrid_exact_max=None):
    """Randomized rank of the last catalog among nonempty references in its size stratum.

    Stratum modes
    -------------
    - m_min=None (default): pooled ranking over all nonempty references.
    - m_min=1: exact-count ranking matching the observation's event count n_o.
    - m_min>1 (e.g., 100): multiset-determined Mondrian size bins of >= m_min items.
    - hybrid_exact_max (e.g., 2): exact strata for n <= hybrid_exact_max, and Mondrian
      bins of >= m_min items (m_min >= 2; hybrid_exact_max=2, m_min=100 is the paper's
      Mondrian-binned hybrid rule) or one pooled bin (m_min=None) for n > hybrid_exact_max.

    Returns p=None and empty_stratum=True when stratum_n == 0 (abstention), matching
    Section 4 of the paper. Lower- and upper-tail intervals are computed directly from
    integer counts (b, e, m) with denominator m + 1.
    """
    import numpy as np

    if isinstance(uniform, bool) or not isinstance(uniform, numbers.Real):
        raise TypeError("uniform must be a real number in [0, 1)")
    u_val = float(uniform)
    if not math.isfinite(u_val) or u_val < 0.0 or u_val >= 1.0:
        raise ValueError(f"uniform must lie in [0, 1), got {uniform!r}")

    scores_seq = list(scores)
    sizes_arr = np.asarray(sizes, dtype=np.int64).ravel()
    if len(scores_seq) == 0 or len(scores_seq) != len(sizes_arr):
        raise ValueError("scores and sizes must have the same non-zero length")

    nonempty = np.array([s is not None for s in scores_seq], dtype=bool)
    if not nonempty[-1]:
        raise ValueError("The observation must be nonempty")
    keep = np.flatnonzero(nonempty[:-1])

    if hybrid_exact_max is not None:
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

    ref = np.array([scores_seq[i] for i in keep], dtype=float)
    observed = float(scores_seq[-1])
    if not np.isfinite(observed) or not np.isfinite(ref).all():
        raise ValueError("Scores must be finite")
    below = int(np.count_nonzero(ref < observed))
    ties = int(np.count_nonzero(ref == observed))
    stratum_n = len(ref)
    if stratum_n == 0:
        return dict(
            p=None,
            stratum_n=0,
            below=0,
            ties=0,
            empty_stratum=True,
            low_interval=None,
            high_interval=None,
            low_interval_exact=None,
            high_interval_exact=None,
        )
    p = float((below + u_val * (ties + 1)) / (stratum_n + 1))
    low_exact, high_exact = _intervals_from_counts(below, ties, stratum_n)
    return dict(
        p=p,
        stratum_n=stratum_n,
        below=below,
        ties=ties,
        empty_stratum=False,
        low_interval_exact=low_exact,
        high_interval_exact=high_exact,
        low_interval=(float(low_exact[0]), float(low_exact[1])),
        high_interval=(float(high_exact[0]), float(high_exact[1])),
    )


def split_rank(cal_scores, test_scores, *, alpha=0.05, lower_is_extreme=False):
    """Finite-sample conformal split-rank calibration for inductive anomaly/density scorers.

    Under fit-conditional exchangeability of each test point with calibration scores from
    a fixed inductive scorer, conservative p-values
        p(x) = (1 + #{s in cal : s >= x}) / (n_cal + 1)   (or s <= x if lower_is_extreme)
    guarantee Pr(p(X_test) <= alpha | fit) <= alpha.
    """
    import numpy as np

    alpha_q = _to_rational(alpha)
    if alpha_q < 0 or alpha_q > 1:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha!r}")
    alpha_f = float(alpha_q)

    cal = np.asarray(cal_scores, dtype=np.float64).ravel()
    test = np.asarray(test_scores, dtype=np.float64).ravel()
    if cal.size == 0:
        raise ValueError("cal_scores must be non-empty")
    if not np.all(np.isfinite(cal)) or not np.all(np.isfinite(test)):
        raise ValueError("cal_scores and test_scores must be finite")

    n_cal = int(cal.size)
    sorted_cal = np.sort(cal)
    if lower_is_extreme:
        ge_count = np.searchsorted(sorted_cal, test, side="right")
    else:
        ge_count = n_cal - np.searchsorted(sorted_cal, test, side="left")
    p_values = (1.0 + ge_count) / (n_cal + 1.0)
    # Exact integer/rational comparison: (1 + ge_count) / (n_cal + 1) <= alpha_q
    max_rank = (alpha_q.numerator * (n_cal + 1)) // alpha_q.denominator
    rejected = (1 + ge_count) <= max_rank
    return dict(
        p_values=p_values,
        rejected=rejected,
        reject_rate=float(np.mean(rejected)) if test.size else None,
        n_cal=n_cal,
        alpha=alpha_f,
    )


__all__ = [
    "loo_scores",
    "loo_brier_scores",
    "size_bins",
    "stratified_rank",
    "split_rank",
    "classify_three_valued",
    "classify_abstention_cause",
    "min_stratum_for_rejection",
]
