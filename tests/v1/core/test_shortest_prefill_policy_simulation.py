# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from tests.v1.core.shortest_prefill_simulation import (
    make_workload,
    run_batch_shortest_prefill,
    run_event_triggered_batch_shortest_prefill,
    run_batch_window_sweep,
    run_policy,
)


def test_shortest_prefill_reduces_mean_wait_for_mixed_workload():
    requests = make_workload("bimodal", seed=42, count=240)
    fcfs = run_policy(requests, "fcfs")
    shortest = run_policy(requests, "shortest_prefill")

    assert shortest["completed_requests"] == fcfs["completed_requests"] == 240
    assert shortest["mean_queue_wait_tokens"] < fcfs["mean_queue_wait_tokens"]


def test_shortest_prefill_reports_long_request_waiting_cost():
    requests = make_workload("heavy_tail", seed=42, count=240)
    shortest = run_policy(requests, "shortest_prefill")

    assert shortest["long_request_count"] > 0
    assert shortest["max_long_request_wait_tokens"] >= shortest["mean_long_request_wait_tokens"]
    assert shortest["max_queue_wait_tokens"] >= shortest["mean_queue_wait_tokens"]


def test_batch_shortest_prefill_finishes_earlier_cohort_before_later_arrivals():
    requests = [
        SimpleNamespace(arrival_time=1.0, service_proxy=1500.0),
        SimpleNamespace(arrival_time=2.0, service_proxy=5.0),
        SimpleNamespace(arrival_time=11.0, service_proxy=1.0),
    ]

    result = run_batch_shortest_prefill(requests, batch_window=10.0)

    # The first cohort is released at t=10. Its short request runs first,
    # then its long request. The later cohort cannot overtake either request.
    assert result["completed_requests"] == 3
    assert result["max_long_request_wait_tokens"] == 14.0
    assert result["max_queue_wait_tokens"] == 1504.0


def test_batch_window_sweep_reuses_one_workload_and_reports_all_candidates():
    requests = make_workload("bimodal", seed=42, count=240)
    sweep = run_batch_window_sweep(requests)

    assert sweep["window_multipliers"] == [1, 2, 4, 8, 16, 32]
    assert len(sweep["candidates"]) == 6
    assert all(candidate["completed_requests"] == 240 for candidate in sweep["candidates"])
    assert sweep["selected_candidate"] is None or (
        sweep["selected_candidate"]["mean_queue_wait_tokens"]
        < run_policy(requests, "fcfs")["mean_queue_wait_tokens"]
        and sweep["selected_candidate"]["max_long_request_wait_tokens"]
        <= run_policy(requests, "fcfs")["max_long_request_wait_tokens"]
    )



def test_event_triggered_batch_freezes_waiting_queue_until_batch_drains():
    requests = [
        SimpleNamespace(arrival_time=0.0, service_proxy=10.0),
        SimpleNamespace(arrival_time=1.0, service_proxy=1500.0),
        SimpleNamespace(arrival_time=2.0, service_proxy=5.0),
        SimpleNamespace(arrival_time=12.0, service_proxy=1.0),
    ]

    result = run_event_triggered_batch_shortest_prefill(requests)

    assert result["completed_requests"] == 4
    # The 5-token request runs before the 1500-token request at t=10.
    # The request arriving at t=12 waits until the frozen batch drains.
    assert result["max_queue_wait_tokens"] == 1503.0


def test_event_triggered_batch_handles_idle_periods_and_completes_once():
    requests = [
        SimpleNamespace(arrival_time=5.0, service_proxy=3.0),
        SimpleNamespace(arrival_time=20.0, service_proxy=7.0),
        SimpleNamespace(arrival_time=21.0, service_proxy=2.0),
    ]

    result = run_event_triggered_batch_shortest_prefill(requests)

    assert result["completed_requests"] == 3
    # First request starts at arrival; the later pair form a batch at t=23.
    assert result["mean_queue_wait_tokens"] == 2.0
