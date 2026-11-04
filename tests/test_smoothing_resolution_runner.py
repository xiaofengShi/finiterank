import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_catalog_smoothing_resolution import arm_names, block_matrix, summarize, tasks  # noqa: E402


def configuration():
    return json.loads((Path(__file__).parents[1] / "configs/catalog_smoothing_resolution_round18_v1.json").read_text())


def test_frozen_matrix_has_unique_seeds_and_sixteen_arms():
    config = configuration()
    formal = tasks(config)
    assert len(formal) == 40000
    assert len({t["seed"] for t in formal}) == len(formal)
    assert len(arm_names(config)) == 16


def test_blocks_partition_the_grid():
    pytest.importorskip("csep", reason="region definition runs in the isolated EarthquakeNPP environment")
    config = configuration()
    sizes = []
    for d in config["coarse_resolutions_degrees"]:
        blocks = block_matrix(config, d)
        assert np.array_equal(np.asarray(blocks.sum(axis=1)).ravel(), np.ones(blocks.shape[0]))
        assert np.all(np.asarray(blocks.sum(axis=0)).ravel() >= 1)
        sizes.append(blocks.shape[1])
    assert sizes == sorted(sizes, reverse=True) and sizes[0] < 7682


def test_check_fails_on_an_invalid_null_panel():
    config = configuration()
    config.update(null_scenarios=config["null_scenarios"][:1], alternative_scenarios=[], budgets_k=[256])
    arms = arm_names(config)
    rows = [dict(scenario_id="null_uniform_2", k=256, p={a: (0.5 if i % 20 else 0.01) for a in arms})
            for i in range(200)]
    assert summarize(rows, config)["calibration_check_passed"]
    rows[0]["p"][arms[0]] = None
    assert not summarize(rows, config)["calibration_check_passed"]
