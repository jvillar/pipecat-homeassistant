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


# A session that ends between a request and its answer took the request with it: on 25-12 "turn off the lights"
# ended at 23:36:59.2 and the session expired at 23:37:00.3. The satellite had stopped sending audio, so nothing
# reopened the session and nobody answered.


def _speech(kind, item="item_1"):
    return type("Evt", (), {"type": kind, "item_id": item, "audio_end_ms": 0, "audio_start_ms": 0})()


@pytest.fixture
def turns(service, monkeypatch):
    service.broadcasts = []
    service.pushed = []

    async def broadcast_frame(frame_cls, **kwargs):
        service.broadcasts.append(frame_cls.__name__)

    async def push_frame(frame, direction=None):
        service.pushed.append(frame)

    async def nothing(*args, **kwargs):
        pass

    monkeypatch.setattr(service, "broadcast_frame", broadcast_frame)
    monkeypatch.setattr(service, "push_frame", push_frame)
    for name in ("start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics",
                 "_truncate_current_audio_response", "_call_event_handler", "run_function_calls"):
        monkeypatch.setattr(service, name, nothing)
    return service


async def _say(svc, *values):
    await svc._send_user_audio(_audio(values[0]))
    await svc._handle_evt_speech_started(_speech("started"))
    for v in values[1:]:
        await svc._send_user_audio(_audio(v))


def _first_bytes(svc):
    import base64

    return [base64.b64decode(e.audio)[0] for e in _audio_events(svc)]


@pytest.mark.asyncio
async def test_a_request_without_answer_is_repeated_when_the_session_expires(turns):
    await _say(turns, 1, 2, 3)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns.sent.clear()
    await turns._handle_session_expired(_expired())
    await _settle()
    assert turns.resets == 1
    # the whole request, then silence so that the server hears it end
    assert _first_bytes(turns) == [1, 2, 3, 0]


@pytest.mark.asyncio
async def test_a_request_without_answer_is_repeated_when_the_connection_is_cut(turns):
    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns.sent.clear()
    turns._mark_connection_lost(_cut())
    await _settle()
    assert _first_bytes(turns) == [1, 2, 0]


@pytest.mark.asyncio
async def test_a_request_cut_half_way_keeps_its_beginning(turns):
    await _say(turns, 1, 2)
    turns.sent.clear()
    await turns._handle_session_expired(_expired())
    await turns._send_user_audio(_audio(3))
    await _settle()
    assert turns.resets == 1
    assert _first_bytes(turns) == [1, 2, 3]


@pytest.mark.asyncio
async def test_the_repeated_request_is_not_announced_or_written_twice(turns):
    from pipecat.frames.frames import TranscriptionFrame

    def heard():
        return type("Evt", (), {"item_id": "item_1", "transcript": "Apaga las luces."})()

    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    await turns.handle_evt_input_audio_transcription_completed(heard())
    await turns._handle_session_expired(_expired())
    await _settle()
    await turns._handle_evt_speech_started(_speech("started", "item_2"))
    await turns._handle_evt_speech_stopped(_speech("stopped", "item_2"))
    await turns.handle_evt_input_audio_transcription_completed(heard())
    assert turns.broadcasts == ["ProposedUserStartedSpeakingFrame", "ProposedUserStoppedSpeakingFrame"]
    assert len([f for f in turns.pushed if isinstance(f, TranscriptionFrame)]) == 1
    # the next request is a normal one again
    await turns._handle_evt_speech_started(_speech("started", "item_3"))
    assert len(turns.broadcasts) == 3


@pytest.mark.asyncio
async def test_an_order_already_carried_out_is_not_repeated(turns):
    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns._pending_function_calls["c1"] = type("Item", (), {"name": "voz_luces_habitacion"})()
    await turns._handle_evt_function_call_arguments_done(
        type("Evt", (), {"arguments": "{}", "call_id": "c1"})()
    )
    await turns._handle_session_expired(_expired())
    await _settle()
    assert turns.resets == 0


@pytest.mark.asyncio
async def test_an_answered_request_is_not_repeated(turns):
    import base64

    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    await turns._handle_evt_audio_delta(
        type("Evt", (), {"response_id": "r1", "item_id": "a1", "content_index": 0,
                         "delta": base64.b64encode(b"\0" * 480).decode()})()
    )
    await turns._handle_session_expired(_expired())
    await _settle()
    assert turns.resets == 0


@pytest.mark.asyncio
async def test_an_old_request_is_not_repeated(turns):
    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns._turn_heard_at -= 60
    await turns._handle_session_expired(_expired())
    await _settle()
    assert turns.resets == 0


@pytest.mark.asyncio
async def test_a_request_is_repeated_only_once(turns):
    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    await turns._handle_session_expired(_expired())
    await _settle()
    await turns._handle_evt_speech_started(_speech("started"))
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    await turns._handle_session_expired(_expired())
    await _settle()
    assert turns.resets == 1


@pytest.mark.asyncio
async def test_a_request_whose_reopening_fails_is_not_answered_later(turns):
    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns.connect_fails = 1
    turns.sent.clear()
    await turns._handle_session_expired(_expired())
    await _settle()
    await turns._send_user_audio(_audio(9))
    await _settle()
    assert _first_bytes(turns) == [9]


@pytest.mark.asyncio
async def test_a_session_about_to_expire_is_renewed_when_somebody_starts_talking(turns):
    await turns._send_user_audio(_audio(1))
    turns._session_started_at = turns._last_user_audio_at - 56 * 60
    await turns._send_user_audio(_audio(2))
    assert turns.resets == 0  # in the middle of a conversation it is left alone
    turns._last_user_audio_at -= 61
    await turns._send_user_audio(_audio(3))
    await _settle()
    assert turns.resets == 1
    assert _first_bytes(turns) == [1, 2, 3]


@pytest.mark.asyncio
async def test_a_result_that_finds_the_session_gone_still_gets_its_answer(turns):
    await turns._handle_session_expired(_expired())
    asked = []

    async def create_response():
        asked.append(turns._api_session_ready)

    await turns._create_response()
    turns._create_response = create_response
    await _settle()
    assert turns.resets == 1
    assert asked == [True]


@pytest.mark.asyncio
async def test_an_old_unanswered_request_is_not_mixed_with_the_next_one(turns):
    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns._last_user_audio_at -= 300
    turns._turn_heard_at -= 300
    await _say(turns, 3, 4)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns.sent.clear()
    await turns._handle_session_expired(_expired())
    await _settle()
    assert _first_bytes(turns) == [3, 4, 0]


@pytest.mark.asyncio
async def test_with_the_microphone_open_an_old_unanswered_request_is_not_mixed_either(turns):
    def second(value):
        return InputAudioRawFrame(audio=bytes([value]) * 48000, sample_rate=24000, num_channels=1)

    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    for _ in range(12):
        await turns._send_user_audio(second(7))
    turns._turn_heard_at -= 12
    await turns._handle_evt_speech_started(_speech("started"))
    await turns._send_user_audio(second(4))
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    turns.sent.clear()
    await turns._handle_session_expired(_expired())
    await _settle()
    assert _first_bytes(turns) == [7, 7, 4, 0]


@pytest.mark.asyncio
async def test_a_slow_reopening_still_hides_the_repetition(turns):
    await _say(turns, 1, 2)
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    await turns._handle_session_expired(_expired())
    turns._last_user_audio_at -= 5
    await _settle()
    await turns._handle_evt_speech_started(_speech("started"))
    await turns._handle_evt_speech_stopped(_speech("stopped"))
    assert len(turns.broadcasts) == 2
