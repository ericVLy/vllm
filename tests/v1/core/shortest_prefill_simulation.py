# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Deterministic single-server scheduling experiment using vLLM request queues.

This is a scheduler-policy experiment, not a GPU or batched-inference benchmark.
Each request's remaining prompt-token count is used as its service-time proxy.
"""

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from vllm.v1.core.sched.request_queue import (
    FCFSRequestQueue,
    ShortestPrefillRequestQueue,
)


def make_workload(name: str, seed: int = 42, count: int = 240) -> list[Any]:
    rng = random.Random(seed)
    if name == "uniform":
        lengths = [rng.randint(64, 2048) for _ in range(count)]
    elif name == "bimodal":
        lengths = [
            rng.randint(64, 256) if rng.random() < 0.8 else rng.randint(1024, 4096)
            for _ in range(count)
        ]
    elif name == "heavy_tail":
        lengths = [min(8192, max(64, int(rng.lognormvariate(5.2, 1.0)))) for _ in range(count)]
    else:
        raise ValueError(f"Unknown workload: {name}")

    mean_service = sum(lengths) / len(lengths)
    target_utilization = 0.75
    arrival = 0.0
    requests = []
    for index, service in enumerate(lengths):
        if index:
            arrival += rng.expovariate(target_utilization / mean_service)
        requests.append(
            SimpleNamespace(
                request_id=f"{name}-{index:04d}",
                num_prompt_tokens=service,
                num_computed_tokens=0,
                num_output_placeholders=0,
                arrival_time=arrival,
                service_proxy=service,
            )
        )
    return requests


def _summarize(
    waits: list[float],
    response_proxies: list[float],
    long_request_waits: list[float],
) -> dict[str, float | int]:
    ordered_waits = sorted(waits)
    p95_index = max(0, int(0.95 * len(ordered_waits)) - 1)
    return {
        "completed_requests": len(waits),
        "mean_queue_wait_tokens": round(sum(waits) / len(waits), 3),
        "p95_queue_wait_tokens": round(ordered_waits[p95_index], 3),
        "max_queue_wait_tokens": round(max(waits), 3),
        "mean_ttft_proxy_tokens": round(
            sum(response_proxies) / len(response_proxies), 3
        ),
        "long_request_count": len(long_request_waits),
        "mean_long_request_wait_tokens": round(
            sum(long_request_waits) / len(long_request_waits), 3
        )
        if long_request_waits
        else 0.0,
        "max_long_request_wait_tokens": round(max(long_request_waits), 3)
        if long_request_waits
        else 0.0,
    }


def _record_completion(
    request: Any,
    now: float,
    waits: list[float],
    response_proxies: list[float],
    long_request_waits: list[float],
) -> None:
    wait = now - request.arrival_time
    service = float(request.service_proxy)
    waits.append(wait)
    response_proxies.append(wait + service)
    if service >= 1024:
        long_request_waits.append(wait)


def run_policy(requests: list[Any], policy: str) -> dict[str, float | int]:
    if policy not in {"fcfs", "shortest_prefill"}:
        raise ValueError(f"Unknown policy: {policy}")

    queue = FCFSRequestQueue() if policy == "fcfs" else ShortestPrefillRequestQueue()
    arrivals = iter(requests)
    next_request = next(arrivals, None)
    now = 0.0
    waits: list[float] = []
    response_proxies: list[float] = []
    long_request_waits: list[float] = []

    while next_request is not None or queue:
        while next_request is not None and next_request.arrival_time <= now:
            queue.add_request(next_request)
            next_request = next(arrivals, None)

        if not queue:
            assert next_request is not None
            now = next_request.arrival_time
            continue

        request = queue.pop_request()
        _record_completion(
            request, now, waits, response_proxies, long_request_waits
        )
        now += float(request.service_proxy)

    return _summarize(waits, response_proxies, long_request_waits)



def run_event_triggered_batch_shortest_prefill(
    requests: list[Any],
) -> dict[str, float | int]:
    """Snapshot the waiting queue at each batch-dispatch opportunity.

    The first request arriving at an idle server is dispatched immediately.
    When that request (or a whole frozen batch) completes, every request that
    has arrived by that instant is frozen into the next batch and sorted by
    shortest service proxy. Arrivals during batch execution wait for the next
    snapshot; no fixed collection window or artificial release delay is used.
    """
    if not requests:
        raise ValueError("requests must not be empty")

    arrivals = iter(requests)
    next_request = next(arrivals, None)
    now = 0.0
    waiting: list[Any] = []
    waits: list[float] = []
    response_proxies: list[float] = []
    long_request_waits: list[float] = []

    while next_request is not None or waiting:
        while next_request is not None and next_request.arrival_time <= now:
            waiting.append(next_request)
            next_request = next(arrivals, None)

        if not waiting:
            assert next_request is not None
            now = next_request.arrival_time
            waiting.append(next_request)
            next_request = next(arrivals, None)
            while next_request is not None and next_request.arrival_time <= now:
                waiting.append(next_request)
                next_request = next(arrivals, None)

        # Freeze the entire queue at this dispatch boundary. New arrivals
        # during this batch are deliberately not admitted until it drains.
        batch = sorted(
            waiting,
            key=lambda request: (request.service_proxy, request.arrival_time),
        )
        waiting = []
        for request in batch:
            _record_completion(
                request, now, waits, response_proxies, long_request_waits
            )
            now += float(request.service_proxy)

    return _summarize(waits, response_proxies, long_request_waits)

def run_batch_shortest_prefill(
    requests: list[Any], batch_window: float
) -> dict[str, float | int]:
    """Run arrival-time cohorts in order; shortest-prefill order within each.

    A cohort contains requests arriving in [k * batch_window,
    (k + 1) * batch_window). It becomes eligible at the end of that window.
    The next cohort cannot start until every request in the current cohort has
    completed, so later arrivals cannot overtake an earlier cohort.
    """
    if batch_window <= 0:
        raise ValueError("batch_window must be positive")
    if not requests:
        raise ValueError("requests must not be empty")

    batches: dict[int, list[Any]] = {}
    for request in requests:
        batch_id = int(request.arrival_time // batch_window)
        batches.setdefault(batch_id, []).append(request)

    now = 0.0
    waits: list[float] = []
    response_proxies: list[float] = []
    long_request_waits: list[float] = []

    for batch_id in sorted(batches):
        # Wait until this arrival-time cohort is closed. If an earlier cohort
        # is still running, now is already later than this release time.
        now = max(now, (batch_id + 1) * batch_window)
        batch = sorted(
            batches[batch_id],
            key=lambda request: (request.service_proxy, request.arrival_time),
        )
        for request in batch:
            _record_completion(
                request, now, waits, response_proxies, long_request_waits
            )
            now += float(request.service_proxy)

    return _summarize(waits, response_proxies, long_request_waits)


def _mean_interarrival(requests: list[Any]) -> float:
    if len(requests) < 2:
        raise ValueError("At least two requests are required")
    return (requests[-1].arrival_time - requests[0].arrival_time) / (
        len(requests) - 1
    )


def run_batch_window_sweep(
    requests: list[Any],
    window_multipliers: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> dict[str, Any]:
    """Sweep fixed windows on one identical request trace.

    Multipliers are relative to the trace's realized mean interarrival time.
    The approximate expected cohort sizes are therefore the multipliers.
    """
    mean_interarrival = _mean_interarrival(requests)
    fcfs = run_policy(requests, "fcfs")
    candidates = []
    for multiplier in window_multipliers:
        window = mean_interarrival * multiplier
        metrics = run_batch_shortest_prefill(requests, window)
        candidates.append(
            {
                "window_multiplier_mean_interarrival": multiplier,
                "batch_window_tokens": round(window, 3),
                "approx_expected_requests_per_batch": multiplier,
                **metrics,
                "mean_wait_vs_fcfs_pct": round(
                    100
                    * (metrics["mean_queue_wait_tokens"] - fcfs["mean_queue_wait_tokens"])
                    / fcfs["mean_queue_wait_tokens"],
                    3,
                ),
            }
        )

    feasible = [
        candidate
        for candidate in candidates
        if candidate["mean_queue_wait_tokens"] < fcfs["mean_queue_wait_tokens"]
        and candidate["max_long_request_wait_tokens"]
        <= fcfs["max_long_request_wait_tokens"]
    ]
    selected = min(
        feasible, key=lambda candidate: candidate["mean_queue_wait_tokens"]
    ) if feasible else None
    return {
        "window_basis": "realized_mean_interarrival_time",
        "window_multipliers": list(window_multipliers),
        "selection_rule": (
            "Among candidates with mean wait below FCFS and maximum long-request "
            "wait no greater than FCFS, select the lowest mean wait."
        ),
        "selected_candidate": selected,
        "candidates": candidates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    results: dict[str, Any] = {
        "experiment": "single_server_nonpreemptive_prefill_proxy",
        "seed": 42,
        "request_count_per_workload": 240,
        "target_utilization": 0.75,
        "service_time_proxy": "remaining_prompt_tokens",
        "batch_policy": (
            "Event-triggered queue snapshot at each batch dispatch boundary; "
            "shortest-prefill order within the frozen batch; arrivals during "
            "execution wait for the next batch. No fixed collection window."
        ),
        "limitations": [
            "Not a GPU benchmark.",
            "Not a model execution-time estimate.",
            "Single-server, non-preemptive, no batching or decode phase.",
            "TTFT proxy is queue wait plus prompt-token service proxy.",
            "Event-triggered batches are a single-server queueing simulation, "
            "not real continuous-batching GPU execution.",
            "A request arriving during a frozen batch cannot overtake that batch.",
        ],
        "workloads": {},
    }
    for workload_name in ("uniform", "bimodal", "heavy_tail"):
        requests = make_workload(workload_name)
        results["workloads"][workload_name] = {
            "fcfs": run_policy(requests, "fcfs"),
            "shortest_prefill": run_policy(requests, "shortest_prefill"),
            "event_triggered_batch_shortest_prefill": (
                run_event_triggered_batch_shortest_prefill(requests)
            ),
            "batch_shortest_prefill_sweep": run_batch_window_sweep(requests),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
