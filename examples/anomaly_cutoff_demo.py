"""Continuous fixed-alpha anomaly cutoff audit on bundled UCI Statlog Landsat (36D).

Reproduces two continuous counterparts of reference-bank evaluation failure using only
NumPy and SciPy on the verbatim bundled archive ``data/attributed/statlog_landsat.zip``:

1. KDE self-kernel reuse: scoring training rows against an in-sample KDE inflates
   their density relative to unseen test points, driving false rejection past 50%.
   Calibrating with ``finiterank.split_rank`` restores nominal 5% false rejection.
2. Transductive ECOD batch leakage (cf. yzhao062/pyod#426): concatenating X_train
   with a mixed test batch leaks anomalies into empirical column CDFs and collapses
   both normal false rejection and anomaly detection. Single-point inductive scoring
   paired with ``finiterank.split_rank`` restores both calibration and detection.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp
from scipy.stats import skew

import finiterank as fr

ROOT = Path(__file__).resolve().parents[1]
LANDSAT_ZIP = ROOT / "data/attributed/statlog_landsat.zip"


def load_landsat() -> tuple[np.ndarray, np.ndarray]:
    with zipfile.ZipFile(LANDSAT_ZIP) as zf:
        tr = np.loadtxt(zf.open("sat.trn"))
        te = np.loadtxt(zf.open("sat.tst"))
    data = np.vstack([tr, te])
    return data[:, :-1], data[:, -1].astype(int)


def kde_neg_log_density(x_fit: np.ndarray, x_eval: np.ndarray, bandwidth: float) -> np.ndarray:
    """Negative Gaussian KDE log-density up to an additive constant (higher = more anomalous)."""
    d2 = cdist(x_eval, x_fit, metric="sqeuclidean")
    return -logsumexp(-0.5 * d2 / (bandwidth**2), axis=1)


def _ecod_batch_scores(x_fit: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Transductive ECOD score matching PyOD 2.0.5 (concatenates X_fit with X_eval)."""
    x_all = np.vstack([x_fit, x_eval])
    n = x_all.shape[0]
    sk = skew(x_all, axis=0, bias=True)
    scores = np.zeros(x_eval.shape[0], dtype=float)
    eval_start = x_fit.shape[0]
    for col in range(x_all.shape[1]):
        vals = x_all[:, col]
        s_sorted = np.sort(vals)
        u_left = np.searchsorted(s_sorted, vals[eval_start:], side="right") / n
        u_right = (n - np.searchsorted(s_sorted, vals[eval_start:], side="left")) / n
        o_left = -np.log(np.clip(u_left, 1e-12, 1.0))
        o_right = -np.log(np.clip(u_right, 1e-12, 1.0))
        o_auto = o_left if sk[col] < 0 else o_right
        scores += np.maximum.reduce([o_left, o_right, o_auto])
    return scores


def _ecod_single_point_scores(x_fit: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Inductive single-point ECOD: scores each point individually against X_fit only."""
    n_fit = x_fit.shape[0]
    n_plus = n_fit + 1
    sk_fit = skew(x_fit, axis=0, bias=True)
    scores = np.zeros(x_eval.shape[0], dtype=float)
    for col in range(x_fit.shape[1]):
        col_sorted = np.sort(x_fit[:, col])
        q = x_eval[:, col]
        u_left = (np.searchsorted(col_sorted, q, side="right") + 1) / n_plus
        u_right = (n_fit - np.searchsorted(col_sorted, q, side="left") + 1) / n_plus
        o_left = -np.log(np.clip(u_left, 1e-12, 1.0))
        o_right = -np.log(np.clip(u_right, 1e-12, 1.0))
        o_auto = o_left if sk_fit[col] < 0 else o_right
        scores += np.maximum.reduce([o_left, o_right, o_auto])
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="UCI Landsat 36D KDE & ECOD fixed-alpha cutoff demo.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Nominal false-rejection level (default: 0.05)")
    parser.add_argument("--bandwidth", type=float, default=1.0, help="Gaussian KDE bandwidth (default: 1.0)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    args = parser.parse_args()

    x_all, y_all = load_landsat()
    rng = np.random.default_rng(args.seed)

    cls1 = x_all[y_all == 1]
    other = x_all[y_all != 1]
    p1 = rng.permutation(len(cls1))
    p_other = rng.permutation(len(other))

    fit_raw = cls1[p1[:500]]
    cal_raw = cls1[p1[500:780]]
    test_norm_raw = cls1[p1[780:1180]]
    test_anom_raw = other[p_other[:1000]]

    mu = fit_raw.mean(axis=0)
    sd = np.where(fit_raw.std(axis=0) > 0, fit_raw.std(axis=0), 1.0)
    x_fit = (fit_raw - mu) / sd
    x_cal = (cal_raw - mu) / sd
    test_norm = (test_norm_raw - mu) / sd
    test_anom = (test_anom_raw - mu) / sd
    test_mix = np.vstack([test_norm, test_anom])
    is_norm = np.arange(len(test_mix)) < len(test_norm)

    kde_fit = kde_neg_log_density(x_fit, x_fit, args.bandwidth)
    kde_cal = kde_neg_log_density(x_fit, x_cal, args.bandwidth)
    kde_test = kde_neg_log_density(x_fit, test_mix, args.bandwidth)

    native_kde_thr = float(np.quantile(kde_fit, 1.0 - args.alpha))
    kde_nat_fpr = 100.0 * float(np.mean(kde_test[is_norm] > native_kde_thr))
    kde_nat_det = 100.0 * float(np.mean(kde_test[~is_norm] > native_kde_thr))
    kde_split = fr.split_rank(kde_cal, kde_test, alpha=args.alpha, lower_is_extreme=False)
    kde_rep_fpr = 100.0 * float(np.mean(kde_split["rejected"][is_norm]))
    kde_rep_det = 100.0 * float(np.mean(kde_split["rejected"][~is_norm]))

    ecod_cal_mix = _ecod_batch_scores(x_fit, x_cal)
    ecod_test_mix = _ecod_batch_scores(x_fit, test_mix)
    mix_out = fr.split_rank(ecod_cal_mix, ecod_test_mix, alpha=args.alpha, lower_is_extreme=False)

    ecod_cal_ind = _ecod_single_point_scores(x_fit, x_cal)
    ecod_test_ind = _ecod_single_point_scores(x_fit, test_mix)
    ind_out = fr.split_rank(ecod_cal_ind, ecod_test_ind, alpha=args.alpha, lower_is_extreme=False)

    print(f"UCI Statlog Landsat 36D (nominal alpha={100*args.alpha:.1f}%, 500 fit / 280 cal / 400 norm + 1,000 anom)")
    print(f"{'Method':<36} | {'Normal FPR':>10} | {'Anomaly Det':>11}")
    print("-" * 64)
    print(f"{'KDE in-sample quantile (bw=1.0)':<36} | {kde_nat_fpr:>9.2f}% | {kde_nat_det:>10.2f}%")
    print(f"{'KDE + finiterank.split_rank':<36} | {kde_rep_fpr:>9.2f}% | {kde_rep_det:>10.2f}%")
    print(
        f"{'Transductive ECOD (mixed batch)':<36} | "
        f"{100*np.mean(mix_out['rejected'][is_norm]):>9.2f}% | {100*np.mean(mix_out['rejected'][~is_norm]):>10.2f}%"
    )
    print(
        f"{'Single-point ECOD + split_rank':<36} | "
        f"{100*np.mean(ind_out['rejected'][is_norm]):>9.2f}% | {100*np.mean(ind_out['rejected'][~is_norm]):>10.2f}%"
    )


if __name__ == "__main__":
    main()
