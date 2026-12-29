# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""``token_id_capture.max_context_rewrites_per_rollout``: a capped context rewrite never reaches the engine.

``resolve_parent`` flags the capture context (``compaction_cap_exceeded``) when a REBASED request would exceed
the cap. The model server then answers with the empty ``finish_reason="length"`` completion it uses for a context
overflow, so the harness ends its turn and the rollout is scored on the work done so far.
"""

import copy
from unittest.mock import MagicMock

import pytest
from starlette.requests import Request

from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.core import NeMoGymChatCompletionCreateParamsNonStreaming
from nemo_gym.models.token_capture.sink import CaptureContext, reset_token_sink, set_token_sink
from responses_api_models.vllm_model.app import VLLMModel, VLLMModelConfig


PLAIN = {"choices": [{"finish_reason": "stop", "message": {"content": "I will continue."}}]}


def _model(**overrides) -> VLLMModel:
    config = VLLMModelConfig(
        host="localhost",
        port=8080,
        entrypoint="",
        name="test",
        model="test",
        base_url="http://worker/v1",
        api_key="unused",  # pragma: allowlist secret
        return_token_id_information=False,
        uses_reasoning_parser=False,
        **overrides,
    )
    return VLLMModel(config=config, server_client=MagicMock(spec=ServerClient, global_config_dict={}))


class Worker:
    """An engine that records every call and answers ``PLAIN``."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def create_chat_completion(self, **body):
        self.calls.append(copy.deepcopy(body))
        reply = copy.deepcopy(PLAIN)
        reply.update(id="cap-test", object="chat.completion", created=0, model="test")
        reply["choices"][0].update(index=0)
        reply["choices"][0]["message"]["role"] = "assistant"
        return reply


def _context(*, capped: bool) -> CaptureContext:
    return CaptureContext(
        capture_key="r1",
        model_call_id="c9",
        token_sink=None,
        rebase_on_output_match=True,
        max_context_rewrites_per_rollout=2,
        compaction_cap_exceeded=capped,
    )


def _body() -> NeMoGymChatCompletionCreateParamsNonStreaming:
    return NeMoGymChatCompletionCreateParamsNonStreaming(
        model="test", messages=[{"role": "user", "content": "What did we do so far?"}]
    )


@pytest.mark.asyncio
async def test_a_capped_context_rewrite_is_answered_locally_with_a_length_finish() -> None:
    model = _model()
    worker = Worker()
    model._clients = [worker]
    request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "cap-test"}})
    token = set_token_sink(_context(capped=True))
    try:
        completion = await model.chat_completions(request, _body())
    finally:
        reset_token_sink(token)
    assert worker.calls == [], "a capped rewrite must never reach the engine"
    assert completion.choices[0].finish_reason == "length"
    assert not completion.choices[0].message.content
    execution = request.state.nemo_gym_model_execution
    assert execution["upstream_attempted"] is False
    assert (execution["response_source"], execution["local_response_reason"]) == ("local", "compaction_cap_exceeded")


@pytest.mark.asyncio
async def test_an_uncapped_call_and_untagged_traffic_reach_the_engine() -> None:
    model = _model()
    worker = Worker()
    model._clients = [worker]
    token = set_token_sink(_context(capped=False))
    try:
        completion = await model.chat_completions(
            Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "cap-test"}}), _body()
        )
    finally:
        reset_token_sink(token)
    assert len(worker.calls) == 1
    assert completion.choices[0].finish_reason == "stop"

    completion = await model.chat_completions(
        Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "cap-test"}}), _body()
    )
    assert len(worker.calls) == 2
    assert completion.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
async def test_the_completions_api_path_answers_a_capped_rewrite_locally_too() -> None:
    model = _model(use_completions_api=True)
    worker = MagicMock()
    model._clients = [worker]
    request = Request({"type": "http", "headers": [], "session": {SESSION_ID_KEY: "cap-test"}})
    token = set_token_sink(_context(capped=True))
    try:
        completion = await model.chat_completions(request, _body())
    finally:
        reset_token_sink(token)
    worker.create_completion.assert_not_called()
    assert completion.choices[0].finish_reason == "length"
    assert request.state.nemo_gym_model_execution["local_response_reason"] == "compaction_cap_exceeded"
