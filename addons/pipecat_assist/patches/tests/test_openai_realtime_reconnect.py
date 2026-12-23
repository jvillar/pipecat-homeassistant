"""OpenAI Realtime: a session that hits the 60-minute limit is reopened on the next user audio.

The Realtime API ends every session after 60 minutes with the error
``session_expired`` and then closes the websocket. Before the fix the service
treated that error as fatal: a voice satellite stayed connected to Pipecat but
nobody answered it any more.
"""

import asyncio

import pytest

from pipecat.frames.frames import InputAudioRawFrame
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService


def _expired():
    return events.parse_server_event(
        '{"type": "error", "event_id": "e1", "error": {"type": "invalid_request_error",'
        ' "code": "session_expired", "message": "Your session hit the maximum duration of 60 minutes."}}'
    )


def _other_error():
    return events.parse_server_event(
        '{"type": "error", "event_id": "e2", "error": {"type": "invalid_request_error",'
        ' "code": "invalid_value", "message": "bad"}}'
    )


def _audio(value: int):
    return InputAudioRawFrame(audio=bytes([value]) * 480, sample_rate=24000, num_channels=1)


@pytest.fixture
def service(monkeypatch):
    svc = OpenAIRealtimeLLMService(api_key="test")
    svc.sent = []
    svc.resets = 0
    svc.errors = []
    svc._api_session_ready = True

    async def send_client_event(event):
        svc.sent.append(event)

    svc.connect_fails = 0

    async def disconnect():
        svc._api_session_ready = False
        svc._websocket = None

    async def connect():
        # The real service runs as a satellite pipeline: no LLM context was ever set.
        assert svc._context is None
        svc.resets += 1
        if svc.connect_fails:
            svc.connect_fails -= 1
            svc._websocket = None
            return
        svc._websocket = object()
        await asyncio.sleep(0)
        await svc._handle_evt_session_updated(None)

    async def push_error(error_msg=None, exception=None, **kwargs):
        svc.errors.append(error_msg)

    async def passthrough(audio, in_rate, out_rate):
        return audio

    monkeypatch.setattr(svc, "send_client_event", send_client_event)
    monkeypatch.setattr(svc, "_disconnect", disconnect)
    monkeypatch.setattr(svc, "_connect", connect)
    monkeypatch.setattr(svc, "push_error", push_error)
    monkeypatch.setattr(svc._resampler, "resample", passthrough)
    monkeypatch.setattr(svc, "create_task", lambda coro, name=None: asyncio.ensure_future(coro))
    return svc


def _audio_events(svc):
    return [e for e in svc.sent if isinstance(e, events.InputAudioBufferAppendEvent)]


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_expired_session_is_not_reported_as_fatal_error(service):
    assert await service._handle_session_expired(_expired()) is True
    assert service.errors == []


@pytest.mark.asyncio
async def test_other_errors_are_not_taken_for_expiry(service):
    assert await service._handle_session_expired(_other_error()) is False
    assert service.resets == 0


@pytest.mark.asyncio
async def test_audio_after_expiry_reopens_the_session_once_and_is_delivered(service):
    await service._handle_session_expired(_expired())
    await service._send_user_audio(_audio(1))
    await service._send_user_audio(_audio(2))
    await _settle()
    assert service.resets == 1
    sent = _audio_events(service)
    assert len(sent) == 2
    import base64
    assert base64.b64decode(sent[0].audio)[0] == 1
    assert base64.b64decode(sent[1].audio)[0] == 2


@pytest.mark.asyncio
async def test_audio_is_sent_directly_while_the_session_is_alive(service):
    await service._send_user_audio(_audio(3))
    assert service.resets == 0
    assert len(_audio_events(service)) == 1


@pytest.mark.asyncio
async def test_a_failed_reopen_is_retried_on_the_next_user_audio(service):
    service.connect_fails = 1
    await service._handle_session_expired(_expired())
    await service._send_user_audio(_audio(4))
    await _settle()
    assert service.resets == 1
    assert _audio_events(service) == []
    await service._send_user_audio(_audio(5))
    await _settle()
    assert service.resets == 2
    assert len(_audio_events(service)) >= 1


# A connection that dies without a close frame (a network cut, 23-12 at 01:47)
# ended the receive task with an exception and nothing reopened it: every later
# wake word hit the dead socket ("Error sending client event: no close frame").


class _DeadSocket:
    def __init__(self, error):
        self.error = error

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise self.error

    async def send(self, message):
        raise self.error


def _cut():
    from websockets.exceptions import ConnectionClosedError

    return ConnectionClosedError(None, None)


@pytest.mark.asyncio
async def test_a_connection_cut_while_receiving_reopens_on_the_next_user_audio(service):
    service._websocket = _DeadSocket(_cut())
    await service._receive_task_handler()
    assert service.errors == []
    await service._send_user_audio(_audio(6))
    await _settle()
    assert service.resets == 1
    assert len(_audio_events(service)) == 1


@pytest.mark.asyncio
async def test_a_connection_cut_while_sending_reopens_instead_of_failing(service):
    service._websocket = _DeadSocket(_cut())
    await service._ws_send({"type": "input_audio_buffer.append", "audio": ""})
    assert service.errors == []
    await service._send_user_audio(_audio(7))
    await _settle()
    assert service.resets == 1
    assert len(_audio_events(service)) == 1


@pytest.mark.asyncio
async def test_a_deliberate_disconnect_is_not_taken_for_a_cut(service):
    service._disconnecting = True
    service._websocket = _DeadSocket(_cut())
    await service._receive_task_handler()
    await service._send_user_audio(_audio(8))
    await _settle()
    assert service.resets == 0
