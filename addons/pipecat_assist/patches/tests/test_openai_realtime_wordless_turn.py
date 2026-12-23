"""OpenAI Realtime: a user turn with no words does not get an answer.

The server's voice detector also fires on a noise or on the tail of the bot's
own voice. It then answers anyway, and with nothing new to say it repeats its
last line (23-12 at 19:42:57: 0.8 s of sound with no transcript, and the
assistant said «Salón: luz encendida.» a second time). When the transcript of
that turn comes back without words, the answer it triggered is cancelled.
"""

import asyncio

import pytest

from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService


def _stopped(item_id):
    return events.parse_server_event(
        '{"type": "input_audio_buffer.speech_stopped", "event_id": "e", "audio_end_ms": 1, "item_id": "%s"}' % item_id
    )


def _created(response_id="r1"):
    return events.parse_server_event(
        '{"type": "response.created", "event_id": "e", "response": {"id": "%s", "object": "realtime.response",'
        ' "status": "in_progress", "status_details": null, "output": [], "usage": null}}' % response_id
    )


def _transcript(item_id, text):
    return events.parse_server_event(
        '{"type": "conversation.item.input_audio_transcription.completed", "event_id": "e",'
        ' "item_id": "%s", "content_index": 0, "transcript": "%s"}' % (item_id, text)
    )


@pytest.fixture
def service(monkeypatch):
    svc = OpenAIRealtimeLLMService(api_key="test")
    svc.sent = []
    svc.interruptions = 0

    async def send_client_event(event):
        svc.sent.append(event)

    async def broadcast_interruption():
        svc.interruptions += 1

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(svc, "send_client_event", send_client_event)
    monkeypatch.setattr(svc, "broadcast_interruption", broadcast_interruption)
    monkeypatch.setattr(svc, "push_frame", nothing)
    monkeypatch.setattr(svc, "broadcast_frame", nothing)
    monkeypatch.setattr(svc, "_call_event_handler", nothing)
    monkeypatch.setattr(svc, "_handle_user_transcription", nothing)
    monkeypatch.setattr(svc, "start_ttfb_metrics", nothing)
    monkeypatch.setattr(svc, "start_processing_metrics", nothing)
    return svc


def _cancels(svc):
    return [e for e in svc.sent if isinstance(e, events.ResponseCancelEvent)]


@pytest.mark.asyncio
async def test_the_answer_to_a_turn_without_words_is_cancelled(service):
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_response_created(_created())
    await service.handle_evt_input_audio_transcription_completed(_transcript("u1", ""))
    assert len(_cancels(service)) == 1
    assert service.interruptions == 0  # it had not sounded yet: its audio is dropped


@pytest.mark.asyncio
async def test_a_transcript_without_words_before_the_answer_cancels_it_when_it_starts(service):
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service.handle_evt_input_audio_transcription_completed(_transcript("u1", " ... "))
    assert _cancels(service) == []
    await service._handle_evt_response_created(_created())
    assert len(_cancels(service)) == 1


@pytest.mark.asyncio
async def test_a_turn_with_words_is_answered(service):
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_response_created(_created())
    await service.handle_evt_input_audio_transcription_completed(_transcript("u1", "Vale."))
    assert _cancels(service) == []
    assert service.interruptions == 0


@pytest.mark.asyncio
async def test_an_old_turn_without_words_does_not_cancel_a_newer_answer(service):
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_speech_stopped(_stopped("u2"))
    await service._handle_evt_response_created(_created())
    await service.handle_evt_input_audio_transcription_completed(_transcript("u1", ""))
    assert _cancels(service) == []


@pytest.mark.asyncio
async def test_an_answer_to_a_tool_result_is_not_taken_for_one_to_the_user(service):
    await service._handle_evt_speech_stopped(_stopped("u1"))
    await service._handle_evt_response_created(_created("r1"))
    await service._handle_evt_response_done(
        events.parse_server_event(
            '{"type": "response.done", "event_id": "e", "response": {"id": "r1", "object": "realtime.response",'
            ' "status": "completed", "status_details": null, "output": [], "usage": null}}'
        )
    )
    await service._handle_evt_response_created(_created("r2"))
    await service.handle_evt_input_audio_transcription_completed(_transcript("u1", ""))
    assert _cancels(service) == []
