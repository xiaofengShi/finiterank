from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_preprint_figures as figures  # noqa: E402


def row(removed, native, reuse, kind="pseudo", events=2):
    return dict(kind=kind, events=events, removed=removed, native=native, reuse_pooled=reuse, independent=.5, symmetric=.5)


def test_cancellation_counts_split_by_removal_and_skip_real_and_empty_rows():
    rows = [row(0, .01, .01), row(1, .5, .01), row(2, None, .01), row(0, .5, .5),
            row(0, .01, .01, kind="real"), row(0, .01, .01, events=0)]
    c = figures.cancellation_counts(rows)
    assert c["tests"] == 4 and c["removed"] == 2
    assert c["counts"]["native"] == dict(kept=1, removed=0)
    assert c["counts"]["reuse_pooled"] == dict(kept=1, removed=2)
    assert c["reuse_only"] == 2 and c["reuse_only_removed"] == 2 and c["native_only"] == 0


def test_parity_points_use_the_exact_recount_only_where_it_exists():
    observed = {rule: dict(rate=.1) for rule in ("native", "native_midrank", "native_strict")}
    observed["native"]["invalid"] = .2
    limit = dict(native=.11, native_midrank=.12, native_strict=.13)
    rows = [dict(scenario="a", k=256, observed=observed, type_limit=dict(invalid=.21, limit=limit), normal_approximation=.3),
            dict(scenario="b", k=256, observed=observed, type_limit=dict(invalid=.21, limit=limit), normal_approximation=.4)]
    ties = dict(a=dict(valid_panels=10, native_exact_rejected=5, native_midrank_exact_rejected=6, native_strict_exact_rejected=7))
    points, approximation = figures.parity_points(rows, ties)
    assert len(points) == 8
    assert points[:4] == [(.21, .2), (.11, .5), (.12, .6), (.13, .7)]
    assert points[5] == (.11, .1) and approximation == [(.3, .5), (.4, .1)]
