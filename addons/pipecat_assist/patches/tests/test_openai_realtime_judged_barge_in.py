"""OpenAI Realtime: talk over the reply is judged before it cuts.

With the screen's mic open while the assistant speaks, the server's voice
detector fires on the TV, on visitors and on the assistant's own echo. The app
decides from the voiceprint: a known voice cuts the reply, anything else is
discarded (its answer cancelled, its words deleted from the conversation).
"""

import pytest

from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService


def _evt(text):
    return events.parse_server_event(text)


def _started(item_id):
    return _evt('{"type": "input_audio_buffer.speech_started", "event_id": "e", "audio_start_ms": 1, "item_id": "%s"}' % item_id)


def _stopped(item_id):
    return _evt('{"type": "input_audio_buffer.speech_stopped", "event_id": "e", "audio_end_ms": 1, "item_id": "%s"}' % item_id)


def _created(response_id="r1"):
    return _evt(
        '{"type": "response.created", "event_id": "e", "response": {"id": "%s", "object": "realtime.response",'
        ' "status": "in_progress", "status_details": null, "output": [], "usage": null}}' % response_id
    )


def _transcript(item_id, text):
    return _evt(
        '{"type": "conversation.item.input_audio_transcription.completed", "event_id": "e",'
        ' "item_id": "%s", "content_index": 0, "transcript": "%s"}' % (item_id, text)
    )


@pytest.fixture
def service(monkeypatch):
    svc = OpenAIRealtimeLLMService(api_key="test")
    svc.sent = []
    svc.interruptions = 0
    svc.truncations = 0

    async def send_client_event(event):
        svc.sent.append(event)

    async def broadcast_interruption():
        svc.interruptions += 1

    async def truncate():
        svc.truncations += 1

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(svc, "send_client_event", send_client_event)
    monkeypatch.setattr(svc, "broadcast_interruption", broadcast_interruption)
    monkeypatch.setattr(svc, "_truncate_current_audio_response", truncate)
    monkeypatch.setattr(svc, "push_frame", nothing)
    monkeypatch.setattr(svc, "broadcast_frame", nothing)
    monkeypatch.setattr(svc, "_call_event_handler", nothing)
    monkeypatch.setattr(svc, "_handle_user_transcription", nothing)
    monkeypatch.setattr(svc, "start_ttfb_metrics", nothing)
    monkeypatch.setattr(svc, "start_processing_metrics", nothing)
    monkeypatch.setattr(svc, "stop_all_metrics", nothing)
    svc.judge_talk_over = True
    return svc


def _of(svc, kind):
    return [e for e in svc.sent if isinstance(e, kind)]


@pytest.mark.asyncio
async def test_speech_over_the_reply_does_not_truncate_it_before_the_verdict(service):
    service._response_active = True
    await service._handle_evt_speech_started(_started("u1"))
    assert service.truncations == 0


@pytest.mark.asyncio
async def test_without_judging_speech_still_truncates_as_before(service):
    service.judge_talk_over = False
    await service._handle_evt_speech_started(_started("u1"))
    assert service.truncations == 1


@pytest.mark.asyncio
async def test_a_discarded_turn_gets_no_answer_and_its_words_are_deleted(service):
    await service._handle_evt_speech_started(_started("u1"))
    await service.discard_user_turn()
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_response_created(_created())
    assert len(_of(service, events.ResponseCancelEvent)) == 1
    await service.handle_evt_input_audio_transcription_completed(_transcript("u1", "y ahora el tiempo"))
    assert [e.item_id for e in _of(service, events.ConversationItemDeleteEvent)] == ["u1"]


@pytest.mark.asyncio
async def test_a_turn_discarded_after_its_answer_started_cancels_it(service):
    await service._handle_evt_speech_started(_started("u1"))
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_response_created(_created())
    await service.discard_user_turn()
    assert len(_of(service, events.ResponseCancelEvent)) == 1


@pytest.mark.asyncio
async def test_discarding_does_not_touch_the_reply_being_spoken(service):
    await service._handle_evt_speech_started(_started("u0"))
    await service._handle_evt_speech_stopped(_stopped("u0"))
    await service._handle_evt_response_created(_created("r0"))
    await service._handle_evt_speech_started(_started("u1"))
    await service.discard_user_turn()
    assert _of(service, events.ResponseCancelEvent) == []
    assert service.interruptions == 0


@pytest.mark.asyncio
async def test_a_cut_cancels_the_reply_on_the_server(service):
    service._response_active = True
    await service._handle_interruption()
    assert len(_of(service, events.ResponseCancelEvent)) == 1
    assert service.truncations == 1


@pytest.mark.asyncio
async def test_a_cut_with_no_reply_cancels_nothing(service):
    await service._handle_interruption()
    assert _of(service, events.ResponseCancelEvent) == []


def _audio(response_id, item_id="a1"):
    return _evt(
        '{"type": "response.output_audio.delta", "event_id": "e", "response_id": "%s", "item_id": "%s",'
        ' "output_index": 0, "content_index": 0, "delta": "AAAA"}' % (response_id, item_id)
    )


def _said(response_id, text):
    return _evt(
        '{"type": "response.output_audio_transcript.delta", "event_id": "e", "response_id": "%s", "item_id": "a1",'
        ' "output_index": 0, "content_index": 0, "delta": "%s"}' % (response_id, text)
    )


def _done(response_id):
    return _evt(
        '{"type": "response.done", "event_id": "e", "response": {"id": "%s", "object": "realtime.response",'
        ' "status": "cancelled", "status_details": null, "output": [], "usage": null}}' % response_id
    )


@pytest.mark.asyncio
async def test_cancelling_the_answer_to_the_echo_leaves_the_reply_playing(service, monkeypatch):
    """The 24-12 failure: the story was all generated, still playing, and the
    answer to the assistant's own echo was cancelled with an interruption that
    cut the story."""
    pushed = []

    async def push_frame(frame, *args, **kwargs):
        pushed.append(frame)

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(service, "push_frame", push_frame)
    monkeypatch.setattr(service, "stop_ttfb_metrics", nothing)
    monkeypatch.setattr(service, "stop_processing_metrics", nothing)
    await service._handle_evt_speech_started(_started("u0"))
    await service._handle_evt_speech_stopped(_stopped("u0"))
    await service._handle_evt_response_created(_created("r0"))
    await service._handle_evt_audio_delta(_audio("r0"))
    await service._handle_evt_response_done(_done("r0"))
    story = len(pushed)

    await service._handle_evt_speech_started(_started("u1"))
    await service.discard_user_turn()
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_response_created(_created("r1"))
    assert len(_of(service, events.ResponseCancelEvent)) == 1
    assert service.interruptions == 0
    await service._handle_evt_audio_delta(_audio("r1", "a2"))
    await service._handle_evt_audio_transcript_delta(_said("r1", "hola"))
    await service._handle_evt_response_done(_done("r1"))
    assert len(pushed) == story
    assert service._response_active is False


@pytest.mark.asyncio
async def test_an_unwanted_answer_that_already_sounded_is_cut(service, monkeypatch):
    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(service, "stop_ttfb_metrics", nothing)
    await service._handle_evt_speech_started(_started("u1"))
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_response_created(_created("r1"))
    await service._handle_evt_audio_delta(_audio("r1"))
    await service.handle_evt_input_audio_transcription_completed(_transcript("u1", "..."))
    assert len(_of(service, events.ResponseCancelEvent)) == 1
    assert service.interruptions == 1


@pytest.mark.asyncio
async def test_the_first_context_after_the_server_answered_asks_for_no_second_answer(service):
    """The first transcription of a session brings the first context frame;
    the server has already answered that turn by itself, so sending the
    conversation again and creating a response answered it twice."""
    from pipecat.processors.aggregators.llm_context import LLMContext

    service._api_session_ready = True
    await service._handle_evt_speech_started(_started("u0"))
    await service._handle_evt_speech_stopped(_stopped("u0"))
    await service._handle_evt_response_created(_created("r0"))
    service._response_active = False
    context = LLMContext(messages=[{"role": "user", "content": "Cuéntame una historia."}])
    await service._handle_context(context, None)
    assert _of(service, events.ResponseCreateEvent) == []
    assert _of(service, events.ConversationItemCreateEvent) == []
    assert service._llm_needs_conversation_setup is False


@pytest.mark.asyncio
async def test_a_first_context_that_brings_a_tool_result_gets_its_answer(service):
    """A pipeline whose first turn calls a tool gets its first context frame
    only when the result arrives (24-12 at 05:01: «apaga la luz del despacho»
    after a long idle). Skipping it as an already-answered turn left the
    result unanswered until the next words, 74 s later."""
    from pipecat.frames.frames import FunctionCallResultFrame
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.frame_processor import FrameDirection

    service._api_session_ready = True
    await service._handle_evt_speech_started(_started("u0"))
    await service._handle_evt_speech_stopped(_stopped("u0"))
    await service._handle_evt_response_created(_created("r0"))
    service._open_function_calls.add("call_1")
    service._response_active = False
    await service._handle_function_call_result(
        FunctionCallResultFrame(
            function_name="voz_luces_habitacion",
            tool_call_id="call_1",
            arguments={},
            result={"decir": "Luz del despacho apagada."},
            run_llm=True,
        )
    )
    await service._handle_context(LLMContext(), FrameDirection.UPSTREAM)
    assert len(_of(service, events.ResponseCreateEvent)) == 1
    assert service._llm_needs_conversation_setup is False
