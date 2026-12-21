"""OpenAI Realtime: no response is asked for while a tool call is still running.

On the first turn of a session the first context frame reaches the service after the model has already
issued a function call, and the service used to create a response at once. The model then spoke with
the call unanswered ("la orden sigue en curso") and the real result, a question, was never said.
"""

import asyncio

import pytest

from pipecat.frames.frames import FunctionCallResultFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService


@pytest.fixture
def service(monkeypatch):
    svc = OpenAIRealtimeLLMService(api_key="test")
    svc.sent = []
    svc._api_session_ready = True
    svc._llm_needs_conversation_setup = False

    async def send_client_event(event):
        svc.sent.append(event)

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(svc, "send_client_event", send_client_event)
    monkeypatch.setattr(svc, "push_frame", nothing)
    monkeypatch.setattr(svc, "start_processing_metrics", nothing)
    monkeypatch.setattr(svc, "start_ttfb_metrics", nothing)
    return svc


def _creates(svc):
    return [e for e in svc.sent if isinstance(e, events.ResponseCreateEvent)]


@pytest.mark.asyncio
async def test_first_context_with_a_tool_call_open_does_not_create_a_response(service):
    service._open_function_calls.add("call_1")
    await service._handle_context(LLMContext(), FrameDirection.DOWNSTREAM)
    assert _creates(service) == []


@pytest.mark.asyncio
async def test_the_response_comes_once_the_result_is_delivered(service):
    service._open_function_calls.add("call_1")
    await service._handle_context(LLMContext(), FrameDirection.DOWNSTREAM)
    await service._handle_function_call_result(
        FunctionCallResultFrame(
            function_name="voz_clima_habitacion",
            tool_call_id="call_1",
            arguments={},
            result={"pregunta": "¿La paso a frío?"},
            run_llm=True,
        )
    )
    await service._handle_context(service._context, FrameDirection.UPSTREAM)
    assert len(_creates(service)) == 1


@pytest.mark.asyncio
async def test_first_context_without_a_tool_call_still_creates_a_response(service):
    await service._handle_context(LLMContext(), FrameDirection.DOWNSTREAM)
    assert len(_creates(service)) == 1
