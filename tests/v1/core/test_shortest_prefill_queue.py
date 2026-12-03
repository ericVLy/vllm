# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm.v1.core.sched.request_queue import (
    SchedulingPolicy,
    ShortestPrefillRequestQueue,
    create_request_queue,
)


def make_request(
    request_id: str,
    prompt_tokens: int,
    computed_tokens: int = 0,
    output_placeholders: int = 0,
    arrival_time: float = 0.0,
):
    return SimpleNamespace(
        request_id=request_id,
        num_prompt_tokens=prompt_tokens,
        num_computed_tokens=computed_tokens,
        num_output_placeholders=output_placeholders,
        arrival_time=arrival_time,
    )


def test_shortest_prefill_orders_by_remaining_prompt_tokens():
    queue = ShortestPrefillRequestQueue()
    long = make_request("long", 100)
    short = make_request("short", 12)
    middle = make_request("middle", 40)

    queue.add_request(long)
    queue.add_request(short)
    queue.add_request(middle)

    assert [request.request_id for request in queue] == [
        "short",
        "middle",
        "long",
    ]
    assert queue.pop_request() is short
    assert queue.pop_request() is middle
    assert queue.pop_request() is long


def test_shortest_prefill_uses_arrival_time_for_ties():
    queue = ShortestPrefillRequestQueue()
    later = make_request("later", 20, arrival_time=2.0)
    earlier = make_request("earlier", 20, arrival_time=1.0)

    queue.add_request(later)
    queue.add_request(earlier)

    assert queue.pop_request() is earlier
    assert queue.pop_request() is later


def test_shortest_prefill_accounts_for_inflight_output_placeholders():
    queue = ShortestPrefillRequestQueue()
    request = make_request(
        "async", prompt_tokens=30, computed_tokens=25, output_placeholders=5
    )
    genuinely_short = make_request("short", prompt_tokens=9)

    queue.add_request(request)
    queue.add_request(genuinely_short)

    assert queue.pop_request() is genuinely_short
    assert queue.pop_request() is request


def test_create_request_queue_supports_shortest_prefill():
    queue = create_request_queue(SchedulingPolicy.SHORTEST_PREFILL)
    assert isinstance(queue, ShortestPrefillRequestQueue)
