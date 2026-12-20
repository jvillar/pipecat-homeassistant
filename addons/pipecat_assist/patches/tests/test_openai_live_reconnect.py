"""OpenAI Live: a session the server expires is reopened on the next user audio.

The Live API closes a session on its own (``session.closed`` with reason
``expired``). Before the fix the service only cleared ``_session_started`` and
then dropped every later audio frame, so a voice satellite stayed connected
but deaf.
"""

import asyncio

import pytest

from pipecat.frames.frames import InputAudioRawFrame
from pipecat.services.openai.live import events
from pipecat.services.openai.live.llm import OpenAILiveLLMService


def _started():
    return events.SessionStartedEvent(
        type="session.started", session=events.SessionResource(id="s1")
    )


def _closed(reason="expired"):
    return events.SessionClosedEvent(type="session.closed", reason=reason)


def _audio(value: int):
    return InputAudioRawFrame(audio=bytes([value]) * 480, sample_rate=24000, num_channels=1)


@pytest.fixture
def service(monkeypatch):
    svc = OpenAILiveLLMService(api_key="test")
    svc.sent = []
    svc.resets = 0

    async def send_client_event(event):
        svc.sent.append(event)

    async def reset_conversation():
        svc.resets += 1
        await asyncio.sleep(0)
        await svc._handle_evt_session_started(_started())

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(svc, "send_client_event", send_client_event)
    monkeypatch.setattr(svc, "reset_conversation", reset_conversation)
    monkeypatch.setattr(svc, "_maybe_send_tools_update", noop)
    monkeypatch.setattr(svc, "_call_event_handler", noop)
    monkeypatch.setattr(svc, "create_task", lambda coro, name=None: asyncio.ensure_future(coro))
    return svc


def _audio_events(svc):
    return [e for e in svc.sent if isinstance(e, events.InputAudioAppendEvent)]


@pytest.mark.asyncio
async def test_expired_session_is_reopened_on_next_user_audio(service):
    await service._handle_evt_session_started(_started())
    await service._handle_evt_session_closed(_closed("expired"))

    await service._send_user_audio(_audio(1))
    for _ in range(5):
        await asyncio.sleep(0)

    assert service.resets == 1
    assert service._session_started


@pytest.mark.asyncio
async def test_audio_spoken_while_reopening_reaches_the_new_session_in_order(service):
    await service._handle_evt_session_started(_started())
    await service._handle_evt_session_closed(_closed("expired"))

    await service._send_user_audio(_audio(1))
    await service._send_user_audio(_audio(2))
    for _ in range(5):
        await asyncio.sleep(0)
    await service._send_user_audio(_audio(3))

    assert len(_audio_events(service)) == 3
    assert service.resets == 1


@pytest.mark.asyncio
async def test_no_reopen_after_a_close_the_client_asked_for(service):
    await service._handle_evt_session_started(_started())
    service._closing_requested = True
    await service._handle_evt_session_closed(_closed("client_requested"))
    service._closing_requested = False

    await service._send_user_audio(_audio(1))
    for _ in range(5):
        await asyncio.sleep(0)

    assert service.resets == 0


@pytest.mark.asyncio
async def test_audio_before_the_first_session_is_still_dropped(service):
    await service._send_user_audio(_audio(1))
    for _ in range(5):
        await asyncio.sleep(0)

    assert service.resets == 0
    assert _audio_events(service) == []
