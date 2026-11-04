from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_shape_prediction_assets as assets  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _bank(day, bank, natives, invalids, lam=4.0):
    row = dict(day=day, bank=bank, events=int(256 * lam), catalogs=256)
    for (key, _, _), native, invalid in zip(assets.BUDGETS, natives, invalids):
        row[key] = dict(lam=lam, occupied_cells=900, invalid=invalid, native=native)
    return row


def _inputs():
    etas_days = [dict(day=f"day_{i:04d}", lam=4.0 + i, occupied_cells=4000 + i, invalid=0.001 * i, native=r,
                      J=7682, k=5000) for i, r in enumerate([0.05, 0.06, 0.04])]
    banks = [_bank(0, "A", [0.01, 0.2, 0.07], [0.1, 0.01, 0.0]), _bank(0, "B", [0.0, 0.3, 0.08], [0.2, 0.02, 0.0]),
             _bank(1, "A", [0.02, 0.25, 0.075], [0.1, 0.0, 0.0]), _bank(1, "B", [0.03, 0.22, 0.072], [0.15, 0.0, 0.0])]
    pooled = [dict(J=7682, k=k, native=n, invalid=i) for k, n, i in [(64, 0.0, 0.5), (256, 0.0, 0.15), (5000, 0.1, 0.001)]]
    daily = [dict(day="0", measured_valid_2k128="", measured_valid_2k512=""),
             dict(day="0", measured_valid_2k128="", measured_valid_2k512=""),
             dict(day="1", measured_valid_2k128="False", measured_valid_2k512="True"),
             dict(day="1", measured_valid_2k128="False", measured_valid_2k512="True")]
    return dict(
        predictions=dict(etas_per_day=etas_days, smash_per_day_bank=banks, smash_pooled_sweep=pooled),
        etas=dict(per_day=[dict(day=d["day"], native=d["native"]) for d in etas_days], predicted_min=0.04,
                  predicted_max=0.06, predicted_invalid_mean=0.001, measured_rate=0.045, measured_ci=[0.035, 0.055],
                  measured_invalid=0.01),
        decision=dict(median_native=0.0735, median_invalid=0.0,
                      thresholds=dict(proceed_rate=0.08, proceed_invalid=0.05, near_nominal_rate=0.06),
                      branch="inconclusive"),
        smash_daily=daily,
        etas_scoring=dict(calibration=dict(
            native=dict(rate=0.045, day_bootstrap_95=[0.035, 0.055], rejected=9, valid=200),
            reuse_pooled=dict(rate=0.13, day_bootstrap_95=[0.1, 0.15]), native_not_valid=2, applicable=200)),
        smash_scoring=dict(cells=[dict(k=64, arm="native_s", applicable=1, invalid=1, valid=0, rejected=0),
                                  dict(k=256, arm="native_s", applicable=1, invalid=0, valid=1, rejected=0)],
                           bank_info=[dict(raw_events=100, retained_events=70), dict(raw_events=100, retained_events=66)]),
        banks=dict(cells=[dict(model=m, k=k, applicable=100, native=dict(valid=60, invalid=40, rejected=r))
                          for m in ("etas", "smash") for k, r in ((64, 0), (256, 0), (1024, 3))]))


def test_summary_keeps_estimates_and_measurements_apart_and_counts_the_interval():
    s = assets.summarise(_inputs())
    assert s["etas_est_median"] == pytest.approx(0.05)
    assert (s["etas_est_inside"], s["etas_est_above"], s["etas_est_below"]) == (2, 1, 0)
    assert s["smash_10000"]["est_median"] == pytest.approx(0.0735)
    assert "meas_invalid" not in s["smash_10000"]  # no measurement exists at 10,000 catalogs
    assert s["smash_128"]["meas_invalid"] == 1.0 and s["smash_512"]["meas_invalid"] == 0.0
    assert s["smash_retained"] == pytest.approx(0.68)
    macros = assets.macros(s)
    assert "\\newcommand{\\ShapeSmashTenKEstMedian}{7.35}" in macros
    assert "\\newcommand{\\ShapeSmashOneTwoEightMeasCount}{1/1}" in macros
    table = assets.table(s)
    assert "Estimate (not measured)" in table and "not run & not run & not run" in table
    assert s["bank_pair"]["smash", 2048]["rate"] == pytest.approx(0.05)
    assert "2{,}048 & not estimated" in table  # a measured budget is never filled with an estimate


@pytest.mark.parametrize("corrupt", [
    lambda i: i["decision"].update(median_native=0.09),
    lambda i: i["etas"].update(measured_rate=0.05),
    lambda i: i["smash_scoring"]["cells"][0].update(invalid=0, valid=1),
    lambda i: i["etas"]["per_day"][0].update(native=0.9),
    lambda i: i["banks"]["cells"][0]["native"].update(invalid=41),
])
def test_disagreeing_inputs_stop_the_build(corrupt):
    inputs = _inputs()
    corrupt(inputs)
    with pytest.raises(ValueError, match="Inputs disagree"):
        assets.summarise(inputs)


def test_clopper_pearson_edges():
    assert assets.clopper_pearson(0, 5)[0] == 0.0 and assets.clopper_pearson(5, 5)[1] == 1.0
    lo, hi = assets.clopper_pearson(7, 13)
    assert lo < 7 / 13 < hi


@pytest.mark.skipif(not (ROOT / assets.SHAPE / "predictions.json").is_file(), reason="stage-0 results not present")
def test_reported_numbers_match_the_stage0_receipt():
    s = assets.summarise(assets.load())
    assert f"{100 * s['etas_est_median']:.2f}" == "5.52"
    assert (s["etas_est_inside"], s["etas_est_above"], s["etas_est_below"]) == (88, 17, 0)
    assert f"{100 * s['etas_meas']:.2f}" == "4.33"
    assert f"{100 * s['smash_10000']['est_median']:.2f}" == "7.57"
    assert f"{100 * s['smash_512']['est_median']:.1f}" == "22.7"
    assert f"{100 * s['smash_512']['est_invalid_median']:.2f}" == "0.63"
    assert f"{100 * s['smash_128']['est_invalid_median']:.1f}" == "10.5"
    assert (s["smash_512"]["meas_invalid_count"], s["smash_128"]["meas_invalid_count"]) == (7, 11)
    assert (s["smash_512"]["meas_rejected"], s["smash_128"]["meas_rejected"]) == (0, 0)
    pair = s["bank_pair"]["smash", 512]
    assert (pair["rejected"], pair["valid"], pair["invalid"], pair["applicable"]) == (0, 524, 473, 997)
