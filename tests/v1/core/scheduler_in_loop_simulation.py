# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Scheduler-in-the-loop CPU experiment.

Uses the real vLLM Scheduler, request queues, token budget, chunked-prefill
logic, and KV-cache manager. GPU execution is replaced by a deterministic
aggregate-token service-time model. Results are scheduling-mechanism evidence,
not GPU performance measurements.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

# The repository's tests/ directory is a namespace package, but some CI
# environments have an unrelated site-packages "tests" package installed.
# Pin the local tests package before importing shared test utilities.
import sys
import types

_tests_root = Path(__file__).resolve().parents[2]
_tests_package = types.ModuleType("tests")
_tests_package.__path__ = [str(_tests_root)]
_tests_package.__package__ = "tests"
sys.modules["tests"] = _tests_package

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.outputs import ModelRunnerOutput


def make_workload(
    name: str, seed: int = 42, count: int = 120, target_utilization: float = 0.75
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    if name == "uniform":
        lengths = [rng.randint(64, 2047) for _ in range(count)]
    elif name == "bimodal":
        lengths = [
            rng.randint(64, 256) if rng.random() < 0.8 else rng.randint(1024, 2047)
            for _ in range(count)
        ]
    elif name == "heavy_tail":
        lengths = [
            min(2047, max(64, int(rng.lognormvariate(5.2, 1.0))))
            for _ in range(count)
        ]
    else:
        raise ValueError(f"Unknown workload: {name}")

    # One aggregate token is one unit of modeled service. The service rate is
    # applied to total tokens scheduled in an iteration, not per request.
    service_rate = 512.0
    mean_interarrival = sum(lengths) / len(lengths) / (
        service_rate * target_utilization
    )
    arrival = 0.0
    workload = []
    for index, length in enumerate(lengths):
        if index:
            arrival += rng.expovariate(1.0 / mean_interarrival)
        workload.append(
            {
                "request_id": f"{name}-{index:04d}",
                "prompt_tokens": length,
                "arrival_time": arrival,
            }
        )
    return workload


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, int(fraction * len(ordered)) - 1)]


def run_scheduler(
    workload: list[dict[str, Any]],
    policy: str,
    *,
    max_num_batched_tokens: int = 512,
    max_num_seqs: int = 16,
    service_rate: float = 512.0,
) -> dict[str, Any]:
    """Run arrivals through the actual vLLM Scheduler with synthetic execution."""
    scheduler = create_scheduler(
        scheduling_policy=policy,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        num_blocks=4096,
        block_size=16,
        enable_chunked_prefill=True,
    )
    requests = [
        create_requests(
            num_requests=1,
            num_tokens=item["prompt_tokens"],
            max_tokens=1,
            req_ids=[item["request_id"]],
        )[0]
        for item in workload
    ]
    by_id = {request.request_id: request for request in requests}
    for request, item in zip(requests, workload):
        request.arrival_time = item["arrival_time"]

    arrivals = iter(workload)
    next_arrival = next(arrivals, None)
    now = 0.0
    first_scheduled: dict[str, float] = {}
    completion_times: dict[str, float] = {}
    iteration_count = 0
    scheduled_token_total = 0
    busy_time = 0.0
    idle_time = 0.0
    max_batch_tokens = 0

    while len(completion_times) < len(workload):
        while next_arrival is not None and next_arrival["arrival_time"] <= now:
            scheduler.add_request(by_id[next_arrival["request_id"]])
            next_arrival = next(arrivals, None)

        # No active work: advance directly to the next arrival.
        if (
            not scheduler.running
            and not scheduler.waiting
            and not scheduler.kv_holding_waiting
            and not scheduler.async_kv_waiting
        ):
            if next_arrival is None:
                break
            idle_time += max(0.0, next_arrival["arrival_time"] - now)
            now = next_arrival["arrival_time"]
            continue

        output = scheduler.schedule()
        scheduled = output.num_scheduled_tokens
        if not scheduled:
            if next_arrival is not None:
                idle_time += max(0.0, next_arrival["arrival_time"] - now)
                now = max(now, next_arrival["arrival_time"])
                continue
            raise RuntimeError("Scheduler made no progress with unfinished requests")

        iteration_count += 1
        batch_tokens = sum(scheduled.values())
        scheduled_token_total += batch_tokens
        max_batch_tokens = max(max_batch_tokens, batch_tokens)
        for request_id in scheduled:
            first_scheduled.setdefault(request_id, now)

        # Deterministic stand-in for one GPU iteration. This deliberately
        # models aggregate token work only; it does not model kernel effects,
        # attention complexity, memory bandwidth, or batch-size efficiency.
        step_duration = batch_tokens / service_rate
        busy_time += step_duration

        req_ids = list(scheduled)
        sampled_token_ids = [
            [0] if by_id[request_id].num_computed_tokens
            >= by_id[request_id].num_prompt_tokens else []
            for request_id in req_ids
        ]
        scheduler.update_from_output(
            output,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=sampled_token_ids,
            ),
        )
        now += step_duration

        for request_id in req_ids:
            request = by_id[request_id]
            if request.is_finished() and request_id not in completion_times:
                completion_times[request_id] = now

    if len(completion_times) != len(workload):
        missing = sorted(set(by_id) - set(completion_times))
        raise RuntimeError(f"Simulation ended with unfinished requests: {missing[:8]}")

    waits = [
        first_scheduled[item["request_id"]] - item["arrival_time"]
        for item in workload
    ]
    flows = [
        completion_times[item["request_id"]] - item["arrival_time"]
        for item in workload
    ]
    long_waits = [
        first_scheduled[item["request_id"]] - item["arrival_time"]
        for item in workload
        if item["prompt_tokens"] >= 1024
    ]
    return {
        "completed_requests": len(completion_times),
        "scheduler_iterations": iteration_count,
        "scheduled_token_total": scheduled_token_total,
        "max_iteration_batch_tokens": max_batch_tokens,
        "modeled_busy_time": round(busy_time, 4),
        "modeled_idle_time": round(idle_time, 4),
        "mean_queue_wait": round(sum(waits) / len(waits), 4),
        "p95_queue_wait": round(_percentile(waits, 0.95), 4),
        "max_queue_wait": round(max(waits), 4),
        "mean_flow_time": round(sum(flows) / len(flows), 4),
        "p95_flow_time": round(_percentile(flows, 0.95), 4),
        "max_flow_time": round(max(flows), 4),
        "long_request_count": len(long_waits),
        "mean_long_request_wait": round(sum(long_waits) / len(long_waits), 4)
        if long_waits else 0.0,
        "max_long_request_wait": round(max(long_waits), 4)
        if long_waits else 0.0,
    }


def run_experiment() -> dict[str, Any]:
    configs = {
        "request_count": 120,
        "seed": 42,
        "target_utilization": 0.75,
        "max_num_batched_tokens": 512,
        "max_num_seqs": 16,
        "modeled_aggregate_token_rate": 512.0,
        "long_request_threshold_tokens": 1024,
    }
    results: dict[str, Any] = {
        "experiment": "vllm_scheduler_in_the_loop_cpu",
        "configuration": configs,
        "semantics": [
            "Real vLLM Scheduler.schedule and update_from_output are used.",
            "Arrivals are admitted between scheduling iterations.",
            "The scheduler's real token budget, chunked prefill and KV manager are active.",
            "GPU execution is replaced by aggregate scheduled tokens divided by a fixed service rate.",
            "No claim about real GPU throughput or latency is made.",
        ],
        "workloads": {},
    }
    for name in ("uniform", "bimodal", "heavy_tail"):
        workload = make_workload(
            name,
            seed=configs["seed"],
            count=configs["request_count"],
            target_utilization=configs["target_utilization"],
        )
        results["workloads"][name] = {
            policy: run_scheduler(
                workload,
                policy,
                max_num_batched_tokens=configs["max_num_batched_tokens"],
                max_num_seqs=configs["max_num_seqs"],
                service_rate=configs["modeled_aggregate_token_rate"],
            )
            for policy in ("fcfs", "shortest_prefill")
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = run_experiment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
