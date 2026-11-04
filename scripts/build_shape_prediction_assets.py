"""Build the shape-estimate macros, appendix table and cross-model figure for the R18 paper.

Everything is read from the stage-0 receipt `results/runs/benchmark_shape_prediction_20261103_v2`
(estimates) and from the two scoring summaries it was checked against (measurements). The
estimates come from saved catalogs fed to the finite-grid marginals of
`native_limit_theory`; they are not measurements, and every output keeps the two apart:
macros carry `Est`/`Meas` in their names, the table has separate column groups, and the figure
uses open markers for estimates and filled markers for measurements. Measured SMASH rejection
rates exist only on one day's pseudo-observations at small budgets (native_bank_repairs); they are
drawn and tabulated beside the estimates for the same budgets, never at another budget.

The inputs are cross-checked before anything is written (per-day ETAS rows against the
calibration receipt, the D1 median against the per-bank rows, the measured ETAS rate against
the scoring summary, the SMASH validity counts against the per-day table). A mismatch stops the
build: numbers are reported, never repaired here.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
SHAPE = 'results/runs/benchmark_shape_prediction_20261103_v2'
ETAS_SCORING = 'results/runs/benchmark_scale_etas_scoring_20261102_v3/summary.json'
SMASH_SCORING = 'results/runs/native_daily_smash_scoring_20261027_v2/summary.json'
# Measured native S-test on each model's own pseudo-observations for one day (1 January 2007),
# conditional on one realised bank pair: the only measured SMASH rejection rates there are.
BANKS = 'results/runs/native_bank_repairs_20261030_v1/summary.json'
# Per-bank budget K -> catalogs scored, 2K. k64/k256 are the measured SMASH budgets.
BUDGETS = [('k64', 64, 128), ('k256', 256, 512), ('k5000', 5000, 10000)]
HEADLINE_J = 7682


def load(root=ROOT):
    shape = root / SHAPE
    with open(shape / 'smash_daily.csv') as handle:
        daily = list(csv.DictReader(handle))
    return dict(predictions=json.loads((shape / 'predictions.json').read_text()),
                etas=json.loads((shape / 'etas_calibration.json').read_text()),
                decision=json.loads((shape / 'decision.json').read_text()),
                smash_daily=daily,
                etas_scoring=json.loads((root / ETAS_SCORING).read_text()),
                smash_scoring=json.loads((root / SMASH_SCORING).read_text()),
                banks=json.loads((root / BANKS).read_text()))


def clopper_pearson(k, n, level=0.95):
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return float(lo), float(hi)


def _check(condition, message):
    if not condition:
        raise ValueError('Inputs disagree: ' + message)


def summarise(inputs):
    pred, etas, decision = inputs['predictions'], inputs['etas'], inputs['decision']
    etas_rows = pred['etas_per_day']
    rates = np.array([r['native'] for r in etas_rows])
    _check(len(etas_rows) == len(etas['per_day']), 'ETAS per-day row counts')
    _check(np.allclose(sorted(rates), sorted(r['native'] for r in etas['per_day'])), 'ETAS per-day rates')
    _check(all(r['J'] == HEADLINE_J and r['k'] == 5000 for r in etas_rows), 'ETAS per-day J or K')
    _check(np.isclose(rates.min(), etas['predicted_min']) and np.isclose(rates.max(), etas['predicted_max']),
           'ETAS per-day extremes')
    measured = inputs['etas_scoring']['calibration']
    lo, hi = etas['measured_ci']
    _check(np.isclose(measured['native']['rate'], etas['measured_rate']) and
           np.allclose(measured['native']['day_bootstrap_95'], [lo, hi]), 'measured ETAS native rate')
    _check(np.isclose(measured['native_not_valid'] / measured['applicable'], etas['measured_invalid']),
           'measured ETAS invalid share')
    lam = np.array([r['lam'] for r in etas_rows])
    occupied = np.array([r['occupied_cells'] for r in etas_rows])
    out = dict(
        etas_days=len(etas_rows), etas_est_median=float(np.median(rates)), etas_est_min=float(rates.min()),
        etas_est_max=float(rates.max()), etas_est_inside=int(((rates >= lo) & (rates <= hi)).sum()),
        etas_est_above=int((rates > hi).sum()), etas_est_below=int((rates < lo).sum()),
        etas_est_invalid_mean=float(etas['predicted_invalid_mean']),
        etas_est_invalid_min=float(min(r['invalid'] for r in etas_rows)),
        etas_est_invalid_max=float(max(r['invalid'] for r in etas_rows)),
        etas_meas=float(etas['measured_rate']), etas_meas_lo=float(lo), etas_meas_hi=float(hi),
        etas_meas_rejected=measured['native']['rejected'], etas_meas_valid=measured['native']['valid'],
        etas_meas_invalid=float(etas['measured_invalid']), etas_meas_not_valid=measured['native_not_valid'],
        etas_meas_applicable=measured['applicable'],
        etas_meas_reuse=float(measured['reuse_pooled']['rate']),
        etas_meas_reuse_lo=float(measured['reuse_pooled']['day_bootstrap_95'][0]),
        etas_meas_reuse_hi=float(measured['reuse_pooled']['day_bootstrap_95'][1]),
        etas_lambda_median=float(np.median(lam)), etas_occupied_min=int(occupied.min()),
        etas_occupied_max=int(occupied.max()), grid_cells=HEADLINE_J)
    out['etas_pooled_mean_count'] = 2 * 5000 * out['etas_lambda_median'] / HEADLINE_J
    banks = pred['smash_per_day_bank']
    out['smash_banks'] = len(banks)
    out['smash_days'] = len({b['day'] for b in banks})
    for key, k, catalogs in BUDGETS:
        native = np.array([b[key]['native'] for b in banks])
        invalid = np.array([b[key]['invalid'] for b in banks])
        q1, q3 = np.percentile(native, [25, 75])  # numpy default (linear) quartiles
        out[f'smash_{catalogs}'] = dict(
            catalogs=catalogs, est_median=float(np.median(native)), est_min=float(native.min()),
            est_max=float(native.max()), est_q1=float(q1), est_q3=float(q3),
            est_invalid_median=float(np.median(invalid)), est_invalid_min=float(invalid.min()),
            est_invalid_max=float(invalid.max()))
    _check(np.isclose(out['smash_10000']['est_median'], decision['median_native']) and
           np.isclose(out['smash_10000']['est_invalid_median'], decision['median_invalid']), 'D1 medians')
    out['gate'], out['gate_branch'] = decision['thresholds'], decision['branch']
    day0 = [b['k256']['native'] for b in banks if b['day'] == 0]
    out['smash_day0_512_est_min'], out['smash_day0_512_est_max'] = float(min(day0)), float(max(day0))
    lam_s = np.array([b['k5000']['lam'] for b in banks])
    out['smash_lambda_median'] = float(np.median(lam_s))
    pooled = {r['k']: r for r in pred['smash_pooled_sweep'] if r['J'] == HEADLINE_J}
    out['smash_pooled'] = {2 * k: dict(est=float(r['native']), est_invalid=float(r['invalid']))
                           for k, r in pooled.items()}
    out['smash_pooled_10000_by_J'] = sorted(float(r['native']) for r in pred['smash_pooled_sweep'] if r['k'] == 5000)
    # Measured SMASH validity: per-day (both banks enter one test), counted from the scoring summary
    # (reject is None <=> invalid) and checked against the per-day table of the receipt.
    cells = {c['k']: c for c in inputs['smash_scoring']['cells'] if c['arm'] == 'native_s'}
    per_day = {}
    for row in inputs['smash_daily']:
        per_day.setdefault(row['day'], row)
    for key, k, catalogs in BUDGETS[:2]:
        c = cells[k]
        column = f'measured_valid_2k{catalogs}'
        flags = [r[column] for r in per_day.values() if r[column] != '']
        _check(len(flags) == c['applicable'] and flags.count('False') == c['invalid'] and
               flags.count('True') == c['valid'], f'SMASH validity at {catalogs} catalogs')
        lo_i, hi_i = clopper_pearson(c['invalid'], c['applicable'])
        out[f'smash_{catalogs}'].update(meas_invalid=c['invalid'] / c['applicable'], meas_invalid_count=c['invalid'],
                                        meas_applicable=c['applicable'], meas_invalid_lo=lo_i, meas_invalid_hi=hi_i,
                                        meas_valid=c['valid'], meas_rejected=c['rejected'])
    out['bank_pair'] = {}
    for cell in inputs['banks']['cells']:
        native = cell['native']
        _check(native['valid'] + native['invalid'] == cell['applicable'], f'bank-pair counts {cell["model"]} {cell["k"]}')
        out['bank_pair'][cell['model'], 2 * cell['k']] = dict(
            applicable=cell['applicable'], valid=native['valid'], invalid=native['invalid'], rejected=native['rejected'],
            rate=native['rejected'] / native['valid'], invalid_share=native['invalid'] / cell['applicable'])
    info = inputs['smash_scoring']['bank_info']
    share = [b['retained_events'] / b['raw_events'] for b in info]
    out['smash_retained'] = sum(b['retained_events'] for b in info) / sum(b['raw_events'] for b in info)
    out['smash_retained_min'], out['smash_retained_max'] = min(share), max(share)
    return out


def pct(x, digits=1):
    return f'{100 * x:.{digits}f}'


def macros(s):
    s128, s512, s10k = s['smash_128'], s['smash_512'], s['smash_10000']
    values = dict(
        ShapeEtasDays=str(s['etas_days']), ShapeEtasEstMedian=pct(s['etas_est_median'], 2),
        ShapeEtasEstMin=pct(s['etas_est_min'], 2), ShapeEtasEstMax=pct(s['etas_est_max'], 2),
        ShapeEtasEstInside=str(s['etas_est_inside']), ShapeEtasEstAbove=str(s['etas_est_above']),
        ShapeEtasEstBelow=str(s['etas_est_below']), ShapeEtasEstInvalid=pct(s['etas_est_invalid_mean'], 2),
        ShapeEtasMeas=pct(s['etas_meas'], 2), ShapeEtasMeasLo=pct(s['etas_meas_lo'], 2),
        ShapeEtasMeasHi=pct(s['etas_meas_hi'], 2), ShapeEtasMeasInvalid=pct(s['etas_meas_invalid'], 2),
        ShapeEtasMeasReuse=pct(s['etas_meas_reuse']),
        ShapeGapEtas=f'{100 * (s["etas_est_median"] - s["etas_meas"]):.1f}',
        ShapeLambdaEtas=f'{s["etas_lambda_median"]:.1f}',
        ShapePooledCountEtas=f'{2 * 5000 * s["etas_lambda_median"] / 1e4:.1f}',  # x 10^4
        ShapeMeanCountEtas=f'{s["etas_pooled_mean_count"]:.1f}',
        ShapeEtasOccupiedMin=f'{s["etas_occupied_min"]:,}'.replace(',', '{,}'),
        ShapeEtasOccupiedMax=f'{s["etas_occupied_max"]:,}'.replace(',', '{,}'),
        ShapeSmashBanks=str(s['smash_banks']), ShapeSmashDays=str(s['smash_days']),
        ShapeSmashTenKEstMedian=pct(s10k['est_median'], 2), ShapeSmashTenKEstMin=pct(s10k['est_min'], 2),
        ShapeSmashTenKEstMax=pct(s10k['est_max'], 2),
        ShapeSmashTenKRatio=f'{s10k["est_median"] / 0.05:.1f}',
        ShapeSmashFiveTwelveEstMedian=pct(s512['est_median']), ShapeSmashFiveTwelveEstMin=pct(s512['est_min']),
        ShapeSmashFiveTwelveEstMax=pct(s512['est_max']),
        ShapeSmashFiveTwelveEstInvalid=pct(s512['est_invalid_median'], 2),
        ShapeSmashOneTwoEightEstInvalid=pct(s128['est_invalid_median']),
        ShapeSmashFiveTwelveMeasInvalid=pct(s512['meas_invalid']),
        ShapeSmashOneTwoEightMeasInvalid=pct(s128['meas_invalid']),
        ShapeSmashFiveTwelveMeasCount=f'{s512["meas_invalid_count"]}/{s512["meas_applicable"]}',
        ShapeSmashOneTwoEightMeasCount=f'{s128["meas_invalid_count"]}/{s128["meas_applicable"]}',
        ShapeSmashFiveTwelveMeasRejected=f'{s512["meas_rejected"]}/{s512["meas_valid"]}',
        ShapeSmashOneTwoEightMeasRejected=f'{s128["meas_rejected"]}/{s128["meas_valid"]}',
        ShapeSmashPooledTenKEst=pct(s['smash_pooled'][10000]['est']),
        ShapeSmashLambda=f'{s["smash_lambda_median"]:.1f}',
        ShapeSmashRetained=pct(s['smash_retained']), ShapeSmashRetainedMin=pct(s['smash_retained_min']),
        ShapeSmashRetainedMax=pct(s['smash_retained_max']),
        ShapeBankSmashFiveTwelveRejected=f'{s["bank_pair"]["smash", 512]["rejected"]}',
        ShapeBankSmashFiveTwelveValid=f'{s["bank_pair"]["smash", 512]["valid"]}',
        ShapeBankSmashFiveTwelveInvalid=pct(s['bank_pair']['smash', 512]['invalid_share']),
        ShapeBankSmashOneTwoEightValid=f'{s["bank_pair"]["smash", 128]["valid"]}',
        ShapeBankSmashOneTwoEightRejected=f'{s["bank_pair"]["smash", 128]["rejected"]}',
        ShapeBankSmashOneTwoEightInvalid=pct(s['bank_pair']['smash', 128]['invalid_share']),
        ShapeBankSmashTwoKValid=f'{s["bank_pair"]["smash", 2048]["valid"]}',
        ShapeBankSmashTwoKRejected=f'{s["bank_pair"]["smash", 2048]["rejected"]}',
        ShapeBankSmashTwoKInvalid=pct(s['bank_pair']['smash', 2048]['invalid_share']),
        ShapeBankEtasFiveTwelveInvalid=pct(s['bank_pair']['etas', 512]['invalid_share']),
        ShapeBankEtasFiveTwelveRejected=f'{s["bank_pair"]["etas", 512]["rejected"]}',
        ShapeSmashDayZeroFiveTwelveEstMin=pct(s['smash_day0_512_est_min']),
        ShapeSmashDayZeroFiveTwelveEstMax=pct(s['smash_day0_512_est_max']),
        ShapeSmashRateRatio=f'{1 / s["smash_retained"]:.2f}',
        ShapeGateProceed=f'{100 * s["gate"]["proceed_rate"]:.0f}',
        ShapeGateProceedInvalid=f'{100 * s["gate"]["proceed_invalid"]:.0f}',
        ShapeGateNearNominal=f'{100 * s["gate"]["near_nominal_rate"]:.0f}',
        ShapeGateBranch=s['gate_branch'])
    lines = ['% Generated by scripts/build_shape_prediction_assets.py from ' + SHAPE + ',',
             '% ' + ETAS_SCORING + ' and ' + SMASH_SCORING + '. Do not edit by hand.',
             '% Est = shape estimate (not a measurement); Meas = measured.']
    lines += [f'\\newcommand{{\\{name}}}{{{value}}}' for name, value in values.items()]
    return '\n'.join(lines) + '\n'


def table(s):
    def est(entry, digits):
        return (f'{pct(entry["est_median"], digits)} {{\\footnotesize[{pct(entry["est_min"], digits)}, '
                f'{pct(entry["est_max"], digits)}]}}')

    def est_inv(entry, digits):
        return (f'{pct(entry["est_invalid_median"], digits)} {{\\footnotesize[{pct(entry["est_invalid_min"], digits)}, '
                f'{pct(entry["est_invalid_max"], digits)}]}}')

    def bank(model, catalogs):
        b = s['bank_pair'][model, catalogs]
        return (f'{pct(b["rate"])}$^*$ {{\\footnotesize({b["rejected"]}/{b["valid"]})}}',
                f'{pct(b["invalid_share"])}$^*$ {{\\footnotesize({b["invalid"]}/{b["applicable"]})}}')

    etas = dict(est_median=s['etas_est_median'], est_min=s['etas_est_min'], est_max=s['etas_est_max'])
    etas_inv = (f'{pct(s["etas_est_invalid_mean"], 2)}$^\\dagger$ {{\\footnotesize[{pct(s["etas_est_invalid_min"], 2)}, '
                f'{pct(s["etas_est_invalid_max"], 2)}]}}')
    rows = [f'ETAS & 10{{,}}000 & {est(etas, 2)} & {etas_inv} & '
            f'{pct(s["etas_meas"], 2)} {{\\footnotesize[{pct(s["etas_meas_lo"], 2)}, {pct(s["etas_meas_hi"], 2)}]}} & '
            f'{pct(s["etas_meas_invalid"], 2)} {{\\footnotesize({s["etas_meas_not_valid"]}/{s["etas_meas_applicable"]})}} & --- \\\\']
    s10k = s['smash_10000']
    rows.append(f'SMASH & 10{{,}}000 & {est(s10k, 2)} & {est_inv(s10k, 2)} & not run & not run & not run \\\\')
    rate, inv = bank('smash', 2048)
    rows.append(f'SMASH & 2{{,}}048 & not estimated & not estimated & {rate} & {inv} & --- \\\\')
    for catalogs, digits in ((512, 2), (128, 1)):
        e = s[f'smash_{catalogs}']
        rate, inv = bank('smash', catalogs)
        real = f'{pct(e["meas_invalid"])} {{\\footnotesize({e["meas_invalid_count"]}/{e["meas_applicable"]})}}'
        rows.append(f'SMASH & {catalogs} & {est(e, 1)} & {est_inv(e, digits)} & {rate} & {inv} & {real} \\\\')
    pooled = s['smash_pooled']
    pooled_row = ('SMASH, pooled$^\\ddagger$ & 10{,}000 / 512 / 128 & ' +
                  ' / '.join(pct(pooled[c]['est']) for c in (10000, 512, 128)) + ' & ' +
                  ' / '.join(pct(pooled[c]['est_invalid']) for c in (10000, 512, 128)) + ' & & & \\\\')
    grid = f'{s["grid_cells"]:,}'.replace(',', '{,}')
    caption = (
        r'\caption{Shape estimates of the native S-test (\emph{estimates, not measurements}) beside what has been '
        r'measured. Each estimate takes one density per day (ETAS: the 10{,}000 scored catalogs of a benchmark day; '
        r'SMASH: one 256-catalog bank of the fourteen-day run) and evaluates the exact finite-grid marginals on the '
        + grid + r'-cell grid (\cref{app:shape}); entries are \% with [min, max] over densities. Native rates are '
        r'among valid tests, invalid shares among applicable ones. Pseudo-observations are draws from the model '
        r'itself. ETAS at 10{,}000: benchmark-scale run (\cref{tab:benchmark}), day-bootstrap interval. '
        r'$^*$One day (1 January 2007), conditional on one realised bank pair, no independent interval '
        r'(\cref{tab:banks}). Real days: the 13 applicable days of the fourteen-day run (\cref{tab:real}). '
        r'Quartiles of the SMASH 10{,}000 estimate: ' + f'{pct(s10k["est_q1"], 2)}--{pct(s10k["est_q3"], 2)}. '
        r'$^\dagger$Mean over days. $^\ddagger$Days 0--9 pooled into one density, to show that pooling shifts '
        r'the estimate.}')
    lines = [
        r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3.5pt}', caption,
        r'\label{tab:shape}', r'\resizebox{\linewidth}{!}{%', r'\begin{tabular}{@{}llrrrrr@{}}', r'\toprule',
        r' & & \multicolumn{2}{c}{Estimate (not measured)} & \multicolumn{2}{c}{Measured, pseudo-obs.} '
        r'& Measured, real \\',
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-7}',
        r'Model & Catalogs & Native & Invalid & Native & Invalid & Invalid \\', r'\midrule',
        *rows, r'\midrule', pooled_row, r'\bottomrule', r'\end{tabular}}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def figure(inputs, s, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    banks = inputs['predictions']['smash_per_day_bank']
    etas_rates = np.array([r['native'] for r in inputs['predictions']['etas_per_day']])
    etas_inv = np.array([r['invalid'] for r in inputs['predictions']['etas_per_day']])
    smash_c, etas_c, reuse_c = '#17a589', '#d35400', '#8e44ad'
    plt.rcParams.update({'font.size': 7, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax_r, ax_i) = plt.subplots(1, 2, figsize=(7.0, 2.0))
    rng = np.random.default_rng(0)  # horizontal jitter of the strip only
    xs = {128: 0.0, 512: 1.0, 2048: 2.0, 10000: 3.0}
    meas = dict(ms=4.5, mec='k', mew=.6, zorder=5, ls='')
    for ax, field in ((ax_r, 'native'), (ax_i, 'invalid')):
        for key, k, catalogs in BUDGETS:
            vals = np.array([b[key][field] for b in banks])
            x = xs[catalogs] - 0.14
            ax.scatter(x + rng.uniform(-.05, .05, len(vals)), 100 * vals, s=6, facecolors='none',
                       edgecolors=smash_c, lw=.5, alpha=.7)
            ax.scatter([x], [100 * np.median(vals)], s=34, marker='D', facecolors='white', edgecolors=smash_c,
                       lw=1.1, zorder=4)
        vals = etas_rates if field == 'native' else etas_inv
        x = xs[10000] + 0.14
        ax.scatter(x + rng.uniform(-.05, .05, len(vals)), 100 * vals, s=6, marker='s', facecolors='none',
                   edgecolors=etas_c, lw=.5, alpha=.6)
        ax.scatter([x], [100 * np.median(vals)], s=34, marker='D', facecolors='white', edgecolors=etas_c, lw=1.1,
                   zorder=4)
        # Measured on SMASH's own pseudo-observations (one day, one bank pair; no interval).
        for catalogs in (128, 512, 2048):
            b = s['bank_pair']['smash', catalogs]
            ax.plot([xs[catalogs] + 0.14], [100 * (b['rate'] if field == 'native' else b['invalid_share'])],
                    marker='o', color=smash_c, **meas)
        ax.set_xticks(list(xs.values()), ['128', '512', '2,048', '10,000'])
        ax.set_xlabel('simulated catalogs $2K$')
    xm = xs[10000] + 0.38
    ax_r.errorbar([xm], [100 * s['etas_meas']], yerr=[[100 * (s['etas_meas'] - s['etas_meas_lo'])],
                                                   [100 * (s['etas_meas_hi'] - s['etas_meas'])]],
                  fmt='s', color=etas_c, capsize=2, lw=.8, **{k: v for k, v in meas.items() if k != 'ls'})
    ax_r.errorbar([xm], [100 * s['etas_meas_reuse']],
                  yerr=[[100 * (s['etas_meas_reuse'] - s['etas_meas_reuse_lo'])],
                        [100 * (s['etas_meas_reuse_hi'] - s['etas_meas_reuse'])]],
                  fmt='^', color=reuse_c, capsize=2, lw=.8, **{k: v for k, v in meas.items() if k != 'ls'})
    ax_r.annotate('', xy=(xm + .02, 100 * s['etas_meas'] + 1.2), xytext=(xm + .02, 100 * s['etas_meas_reuse'] - 1.2),
                  arrowprops=dict(arrowstyle='->', color='0.25', lw=.8))
    ax_r.text(xm + .1, 100 * (s['etas_meas'] + s['etas_meas_reuse']) / 2,
              f'removal offsets\nreuse: {pct(s["etas_meas_reuse"])}%\n$\\to$ {pct(s["etas_meas"])}%',
              fontsize=5.5, va='center', ha='left', color='0.2')
    ax_r.axhline(5, color='0.4', lw=.8, ls='--')
    ax_r.set_ylabel('native rejection (% of valid)')
    ax_r.set_ylim(-1, 31)
    ax_r.set_xlim(-.45, 4.3)
    ax_r.axvspan(xs[512] - .32, xs[512] + .32, color='#f2d7d5', alpha=.5, zorder=0, lw=0)
    ax_r.text(xs[512], 30.5, 'estimate fails', fontsize=5.5, ha='center', va='top', color='#922b21')
    ax_r.set_title('(a) rejection of a correct forecast', fontsize=7)
    for catalogs in (128, 512):
        e = s[f'smash_{catalogs}']
        ax_i.errorbar([xs[catalogs] + 0.3], [100 * e['meas_invalid']],
                      yerr=[[100 * (e['meas_invalid'] - e['meas_invalid_lo'])],
                            [100 * (e['meas_invalid_hi'] - e['meas_invalid'])]],
                      fmt='v', color=smash_c, capsize=2, lw=.8, **{k: v for k, v in meas.items() if k != 'ls'})
        ax_i.axvspan(xs[catalogs] - .32, xs[catalogs] + .4, color='#f2d7d5', alpha=.5, zorder=0, lw=0)
    ax_i.text(.55, 101, 'estimate fails', fontsize=5.5, ha='center', va='top', color='#922b21')
    ax_i.plot([xm], [100 * s['etas_meas_invalid']], marker='s', color=etas_c, **meas)
    ax_i.annotate(f'ETAS: estimate {pct(s["etas_est_invalid_mean"], 2)}%,\nmeasured {pct(s["etas_meas_invalid"], 2)}%',
                  xy=(xm, 100 * s['etas_meas_invalid']), xytext=(xs[10000] - .3, 30), fontsize=5.5, ha='center',
                  color='0.2', arrowprops=dict(arrowstyle='-', color='0.5', lw=.5))
    ax_i.set_xlim(-.45, 3.75)
    ax_i.set_ylim(-2, 102)
    ax_i.set_ylabel('no native result (% of tests)')
    ax_i.set_title('(b) invalid share', fontsize=7)
    handles = [Line2D([], [], ls='', marker='D', mfc='white', mec='0.3', label='estimate: median (open = not measured)'),
               Line2D([], [], ls='', marker='o', mfc='none', mec='0.3', ms=3, label='estimate: one density'),
               Line2D([], [], ls='', marker='o', color='0.3', mec='k', label='measured, own pseudo-obs.'),
               Line2D([], [], ls='', marker='v', color='0.3', mec='k', label='measured, real days'),
               Line2D([], [], ls='', marker='s', color=smash_c, label='SMASH'),
               Line2D([], [], ls='', marker='s', color=etas_c, label='ETAS'),
               Line2D([], [], ls='', marker='^', color=reuse_c, mec='k', label='ETAS reuse control')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=5.8, frameon=False, handletextpad=.25,
               columnspacing=1.2)
    fig.tight_layout(pad=.3, rect=(0, .15, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix('.pdf'))
    fig.savefig(output.with_suffix('.png'), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paper = ROOT / 'paper/r18_consolidated_20261030_v1'
    parser.add_argument('--macros', type=Path, default=paper / 'shape_numbers.tex')
    parser.add_argument('--table', type=Path, default=paper / 'tables/shape_prediction.tex')
    parser.add_argument('--figure', type=Path, default=paper / 'figures/shape_prediction')
    args = parser.parse_args()
    inputs = load()
    numbers = summarise(inputs)
    args.macros.write_text(macros(numbers))
    args.table.write_text(table(numbers))
    figure(inputs, numbers, args.figure)
    print(json.dumps({k: v for k, v in numbers.items() if not isinstance(v, (dict, list))}, indent=1))


if __name__ == '__main__':
    main()
