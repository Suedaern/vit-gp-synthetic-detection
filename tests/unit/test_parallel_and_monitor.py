"""Bounded parallel map and resource monitoring."""

from __future__ import annotations

import pytest

from vitgp.utils.parallel import bounded_map
from vitgp.utils.resources import ResourceMonitor, process_peak_rss_bytes


def test_serial_and_parallel_preserve_order() -> None:
    items = list(range(-20, 20))
    expected = [abs(i) for i in items]
    assert list(bounded_map(abs, items)) == expected
    assert list(bounded_map(abs, items, n_jobs=2, chunksize=3)) == expected


def test_single_item_runs_serially() -> None:
    assert list(bounded_map(abs, [-1], n_jobs=4)) == [1]


@pytest.mark.parametrize(
    ("kwargs", "fragment"), [({"n_jobs": 0}, "n_jobs"), ({"chunksize": 0}, "chunksize")]
)
def test_invalid_arguments_fail_eagerly(kwargs, fragment) -> None:
    with pytest.raises(ValueError, match=fragment):
        bounded_map(abs, [1, 2], **kwargs)  # no iteration needed


def test_resource_monitor_reports_defined_quantities() -> None:
    with ResourceMonitor(interval_s=0.01) as monitor:
        data = bytearray(20 * 1024 * 1024)  # allocate ~20 MiB
        sum(range(10_000))
    del data
    result = monitor.result
    assert set(result) == {
        "wall_time_s",
        "cpu_time_s",
        "rss_start_bytes",
        "process_peak_rss_bytes",
        "sampled_peak_total_rss_bytes",
    }
    assert result["wall_time_s"] > 0
    assert result["sampled_peak_total_rss_bytes"] >= result["rss_start_bytes"] > 0
    peak = process_peak_rss_bytes()
    # Linux ru_maxrss is updated lazily (per-thread RSS counters) and can trail the current
    # psutil RSS by a few pages, so allow a small tolerance instead of a strict >=.
    tolerance = 4 * 1024 * 1024
    assert peak is None or peak >= result["rss_start_bytes"] - tolerance
