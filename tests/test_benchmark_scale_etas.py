import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_benchmark_scale_etas import CHUNKS, jobs, registered_days  # noqa: E402
from score_benchmark_scale_etas import summarize, verdict  # noqa: E402

CONFIG = json.loads((Path(__file__).parents[1] / "configs/benchmark_scale_etas_round18_v1.json").read_text())


def test_registered_days_and_chunk_layout():
    days = registered_days(CONFIG)
    assert len(days) == 105 and len(set(days)) == 105
    assert days[-7:] == list(range(4568, 4575))
    assert sum(n for _, n in CHUNKS) == 2 * CONFIG["k"] + CONFIG["pseudo_observations_per_day"]
    assert jobs(days)[0][0] >= 4568


def test_verdicts_and_transitions():
    assert [verdict(None, .05), verdict(.01, .05), verdict(.5, .05)] == ["not valid", "reject", "pass"]
    pseudo = [dict(day=d, kind="pseudo", events=1, native=.5, native_status="normal", removed=0, tie_fraction=0.,
                   reuse_pooled=.5, independent=.5, symmetric=.5) for d in (1, 2)]
    real = [dict(day=1, kind="real", events=1, native=None, native_status="not-valid", removed=1, tie_fraction=None,
                 reuse_pooled=.01, independent=.01, symmetric=.01, native_reimplementation=None,
                 native_reimplementation_status="not-valid"),
            dict(day=2, kind="real", events=2, native=.3, native_status="normal", removed=0, tie_fraction=.1,
                 reuse_pooled=.3, independent=.3, symmetric=.3, native_reimplementation=.31,
                 native_reimplementation_status="normal")]
    small = [dict(day=1, kind="real", events=1, native=.2, symmetric=.01), dict(day=2, kind="real", events=2, native=.3, symmetric=.3)]
    out = summarize(pseudo + real, dict(CONFIG, days=[1, 2]), small)
    assert out["real_transitions"] == {"not valid -> reject": 1, "pass -> pass": 1}
    assert [d["day"] for d in out["real_disagreements"]] == [1]
    assert out["pycsep_versus_reimplementation"]["differ"] == 1
    assert out["pycsep_versus_reimplementation"]["verdict_differs"] == 0
    assert out["budget_512_vs_10000"]["native"] == {"pass (512) -> not valid (10,000)": 1, "pass (512) -> pass (10,000)": 1}
