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
