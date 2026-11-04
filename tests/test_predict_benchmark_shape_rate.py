import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict_benchmark_shape_rate import (calibration_verdict, decide_d1, density,  # noqa: E402
                                          main, occupancy)

CONFIG = Path(__file__).parents[1] / "configs/benchmark_shape_prediction_round18_v1.json"
THRESHOLDS = dict(invalid_limit=0.10, proceed_rate=0.08, proceed_invalid=0.05, near_nominal_rate=0.06)


def test_occupancy_counts_catalogs_per_file_because_ids_restart_per_chunk(tmp_path):
    rows = "catalog_id,lat,lon\n0,36.0,-117.0\n1,36.2,-117.2\n"
    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text(rows)
    counts, catalogs = occupancy([tmp_path / "a.csv", tmp_path / "b.csv"], "lat", "lon")
    assert catalogs == 4  # 2 per file; ids alone would say 2
    assert sum(counts.values()) == 4
    assert counts[(36.2, -117.2)] == 2  # same id in a different file, same cell


def test_density_pads_zeros_records_truncation_and_normalises():
    counts = {(35.0, -118.0): 3, (36.0, -117.0): 1}
    p, shape = density(counts, 4)
    assert list(p) == [0.75, 0.25, 0.0, 0.0]  # sorted by key, empty cells exact zero
    assert p.sum() == 1.0
    assert shape == dict(occupied_cells=2, used_cells=2, min_positive_mass=0.25)
    p_small, shape = density(counts, 1)
    assert shape["used_cells"] == 1 and shape["occupied_cells"] == 2  # truncation recorded


def test_decide_d1_takes_every_branch_in_order():
    high_invalid = decide_d1([0.09, 0.09], [0.11, 0.11], THRESHOLDS)
    assert high_invalid["branch"] == "coverage_first"  # invalid rule outranks rejection
    assert decide_d1([0.08, 0.09], [0.0, 0.01], THRESHOLDS)["branch"] == "proceed"
    assert decide_d1([0.05, 0.06], [0.0, 0.02], THRESHOLDS)["branch"] == "no_gpu"
    assert decide_d1([0.07, 0.07], [0.0, 0.0], THRESHOLDS)["branch"] == "inconclusive"
    assert decide_d1([0.09, 0.09], [0.06, 0.06], THRESHOLDS)["branch"] == "inconclusive"  # invalid in (0.05, 0.10]


def test_calibration_verdict_reports_all_three_containments():
    measured = dict(rate=0.043, day_bootstrap_95=[0.032, 0.057], invalid_share=0.011)
    inside = calibration_verdict([0.053, 0.055], [0.001], measured)
    assert inside["predicted_inside_measured_ci"] and inside["direction_consistent"]
    assert not inside["predicted_covers_measured_point"] and inside["intervals_overlap"]
    outside = calibration_verdict([0.07, 0.08], [0.001], measured)
    assert not outside["direction_consistent"] and not outside["intervals_overlap"]


def test_frozen_config_carries_every_number_the_runner_reads():
    config = json.loads(CONFIG.read_text())
    assert config["densities"]["etas_reference_chunks"] == 20
    assert len(config["densities"]["etas_pooled_days"]) == 4
    assert len(config["densities"]["smash_pooled_days"]) == 10
    assert config["prediction"]["monte_carlo"] == dict(references=400000, observations=200000)
    assert config["prediction"]["headline_J"] == 7682
    assert config["prediction"]["budgets_K"]["smash_per_day_bank"][-1] == 5000
    assert set(config["decision_gate_D1"]["thresholds"]) == set(THRESHOLDS)
    assert {rule["id"] for rule in config["decision_gate_D1"]["rules_in_order"]} == {
        "coverage_first", "proceed", "no_gpu", "inconclusive"}
    assert 7 in config["prediction"]["seeds"]["etas_pooled_sweep_by_J"].values()
    assert 11 in config["prediction"]["seeds"]["smash_pooled_sweep_by_J"].values()


def write_catalog(path, n_catalogs, n_events, rng, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["catalog_id", *columns])
        for catalog in range(n_catalogs):
            for _ in range(n_events):
                writer.writerow([catalog, round(rng.uniform(35.0, 36.0), 3), round(rng.uniform(-118.0, -117.0), 3)])


def test_runner_end_to_end_on_a_synthetic_tree(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    for day in ("day_00", "day_49"):
        for chunk in range(2):
            write_catalog(tmp_path / f"etas/{day}/chunk_{chunk:02d}/catalogs.csv", 4, 6, rng,
                          ("latitude", "longitude"))
    for bank in ("A", "B"):
        write_catalog(tmp_path / f"smash/formal/worker_0/day_00_{bank}/SMASH/SMASH_daily_forecasts/"
                     "ComCat/CSEP_day_0.csv", 4, 6, rng, ("lat", "lon"))
    (tmp_path / "etas_scored.json").write_text(json.dumps(dict(calibration=dict(
        native=dict(rejected=2, valid=40, rate=0.05, day_bootstrap_95=[0.03, 0.07]),
        native_not_valid=1, applicable=41))))
    (tmp_path / "smash_scored.json").write_text(json.dumps([
        dict(day_number=0, k=64, spatial_applicable=True, native=dict(S=dict(valid=False))),
        dict(day_number=0, k=256, spatial_applicable=False, native=dict(S=dict(valid=False)))]))
    config = json.loads(CONFIG.read_text())
    config["inputs"] = dict(etas_run=str(tmp_path / "etas"), etas_scoring_summary=str(tmp_path / "etas_scored.json"),
                            smash_run=str(tmp_path / "smash"), smash_scoring_daily=str(tmp_path / "smash_scored.json"))
    config["densities"]["etas_reference_chunks"] = 2
    config["densities"]["etas_pooled_days"] = ["00", "49"]
    config["densities"]["etas_pooled_chunks"] = 1
    config["prediction"]["monte_carlo"] = dict(references=4000, observations=2000)
    config["prediction"]["grid_J_sweep"] = [500, 507]
    config["prediction"]["headline_J"] = 507
    config["prediction"]["seeds"]["etas_pooled_sweep_by_J"] = {"500": 5, "507": 7}
    config["prediction"]["seeds"]["smash_pooled_sweep_by_J"] = {"500": 9, "507": 11}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))

    monkeypatch.setattr(sys, "argv", ["predict_benchmark_shape_rate.py", "--config", str(config_path),
                                      "--output", str(tmp_path / "out")])
    main()

    predictions = json.loads((tmp_path / "out" / "predictions.json").read_text())
    assert len(predictions["etas_per_day"]) == 2
    assert len(predictions["smash_per_day_bank"]) == 2
    assert len(predictions["etas_pooled_sweep"]) == 2
    assert len(predictions["smash_pooled_sweep"]) == 6  # 2 J values x 3 budgets
    for row in predictions["etas_per_day"] + predictions["smash_pooled_sweep"]:
        assert 0 <= row["native"] <= 1 and 0 <= row["invalid"] <= 1

    daily = list(csv.DictReader(open(tmp_path / "out" / "smash_daily.csv")))
    assert len(daily) == 2
    assert daily[0]["measured_valid_2k128"] == "False" and daily[0]["measured_valid_2k512"] == ""  # inapplicable

    calibration = json.loads((tmp_path / "out" / "etas_calibration.json").read_text())
    assert calibration["measured_counts"] == dict(rejected=2, valid=40)
    assert isinstance(calibration["direction_consistent"], bool)

    receipt = json.loads((tmp_path / "out" / "decision.json").read_text())
    assert receipt["branch"] in {"coverage_first", "proceed", "no_gpu", "inconclusive"}
    assert receipt["rule"]["id"] == receipt["branch"]
    assert len(receipt["per_day_bank_k5000"]) == 2
