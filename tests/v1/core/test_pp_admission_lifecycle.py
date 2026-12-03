# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from collections import deque
from unittest.mock import MagicMock

import pytest

from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCore, EngineCoreProc


@pytest.mark.parametrize(
    ("pp_admission", "deferred_step", "queue_size", "expected"),
    [
        (True, None, 2, True),
        (False, None, 2, False),
        (True, object(), 2, False),
        (True, None, 1, False),
    ],
)
def test_wait_for_new_request_respects_admission_gates(
    pp_admission, deferred_step, queue_size, expected
):
    """Only PP admission with no deferred step and a free slot polls for ADD."""
    core = MagicMock()
    core._pp_admission = pp_admission
    core.deferred_step = deferred_step
    core.batch_queue_size = queue_size
    core._handle_inputs_while_waiting.return_value = True
    batch_queue = deque([(MagicMock(name="oldest_future"), MagicMock(), MagicMock())])

    result = EngineCore._wait_for_new_request(core, batch_queue)

    assert result is expected
    if expected:
        core._handle_inputs_while_waiting.assert_called_once_with(
            batch_queue[-1][0], stop_on_add=True
        )
    else:
        core._handle_inputs_while_waiting.assert_not_called()


def _input_waiter():
    core = EngineCoreProc.__new__(EngineCoreProc)
    core.input_queue = queue.Queue()
    core._deferred_inputs = deque()
    core._handle_client_request = MagicMock()
    return core


def _ready_later_future(*poll_results):
    future = MagicMock()
    future.poll.side_effect = poll_results
    future.wait_briefly.return_value = None
    return future


def test_waiting_for_output_handles_add_and_stops_for_admission():
    core = _input_waiter()
    core.input_queue.put((EngineCoreRequestType.ADD, "new-request"))

    result = EngineCoreProc._handle_inputs_while_waiting(
        core, _ready_later_future(False), stop_on_add=True
    )

    assert result is True
    core._handle_client_request.assert_called_once_with(
        EngineCoreRequestType.ADD, "new-request"
    )
    assert core._deferred_inputs == deque()


def test_waiting_for_output_handles_abort_without_triggering_admission():
    core = _input_waiter()
    core.input_queue.put((EngineCoreRequestType.ABORT, ["request-1"]))

    result = EngineCoreProc._handle_inputs_while_waiting(
        core, _ready_later_future(False, True), stop_on_add=True
    )

    assert result is False
    core._handle_client_request.assert_called_once_with(
        EngineCoreRequestType.ABORT, ["request-1"]
    )
    assert core._deferred_inputs == deque()


def test_waiting_for_output_defers_utility_until_batch_completes():
    core = _input_waiter()
    request = (EngineCoreRequestType.UTILITY, {"method": "profile"})
    core.input_queue.put(request)

    result = EngineCoreProc._handle_inputs_while_waiting(
        core, _ready_later_future(False), stop_on_add=True
    )

    assert result is False
    core._handle_client_request.assert_not_called()
    assert list(core._deferred_inputs) == [request]
    assert core.input_queue.empty()
