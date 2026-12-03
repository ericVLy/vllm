# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.v1.core.utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


def test_scheduler_selects_shortest_waiting_prefill_first():
    scheduler = create_scheduler(
        max_num_batched_tokens=256,
        max_model_len=256,
        scheduling_policy="shortest_prefill",
    )
    long_request = create_requests(
        num_requests=1,
        num_tokens=100,
        req_ids=["long"],
        max_tokens=8,
    )[0]
    short_request = create_requests(
        num_requests=1,
        num_tokens=10,
        req_ids=["short"],
        max_tokens=8,
    )[0]

    scheduler.add_request(long_request)
    scheduler.add_request(short_request)
    output = scheduler.schedule()

    assert list(output.num_scheduled_tokens) == ["short", "long"]
    assert output.num_scheduled_tokens["short"] == 10
    assert output.num_scheduled_tokens["long"] == 100
