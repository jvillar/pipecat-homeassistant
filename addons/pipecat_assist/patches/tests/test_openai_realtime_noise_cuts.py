"""OpenAI Realtime: a noise does not cost the user an answer nor an order.

The server cancels the running response as soon as it hears anything, even with
interrupt_response off (28-12 at 21:55:20: a click 0.5 s after «consigna
veintidós» cancelled the order already sent and «Hasta luego» was the answer).
"""

import asyncio
import base64

import pytest

from pipecat.frames.frames import InterruptionFrame, TTSAudioRawFrame
from pipecat.services.openai.realtime import events
from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService


def _e(text):
    return events.parse_server_event(text)


def _started(item):
    return _e('{"type":"input_audio_buffer.speech_started","event_id":"e","audio_start_ms":1,"item_id":"%s"}' % item)


def _stopped(item):
    return _e('{"type":"input_audio_buffer.speech_stopped","event_id":"e","audio_end_ms":1,"item_id":"%s"}' % item)


def _response(kind, rid, status="in_progress", details="null"):
    return _e(
        '{"type":"response.%s","event_id":"e","response":{"id":"%s","object":"realtime.response","status":"%s",'
        '"status_details":%s,"output":[],"usage":null}}' % (kind, rid, status, details)
    )


def _created(rid):
    return _response("created", rid)


def _done(rid):
    return _response("done", rid, "completed")


def _cut(rid):
    return _response("done", rid, "cancelled", '{"type":"cancelled","reason":"turn_detected"}')


def _audio(rid, item="a1"):
    return _e(
        '{"type":"response.output_audio.delta","event_id":"e","response_id":"%s","item_id":"%s","output_index":0,'
        '"content_index":0,"delta":"%s"}' % (rid, item, base64.b64encode(b"\0\0" * 240).decode())
    )


def _transcript(item, text):
    return _e(
        '{"type":"conversation.item.input_audio_transcription.completed","event_id":"e","item_id":"%s",'
        '"content_index":0,"transcript":"%s"}' % (item, text)
    )


@pytest.fixture
def svc(monkeypatch):
    s = OpenAIRealtimeLLMService(api_key="test")
    s.sent, s.pushed, s.owed = [], [], 0

    async def send(event):
        s.sent.append(event)

    async def push(frame, *a, **k):
        s.pushed.append(frame)

    async def nothing(*a, **k):
        return None

    def owed():
        s.owed += 1

    monkeypatch.setattr(s, "send_client_event", send)
    monkeypatch.setattr(s, "push_frame", push)
    for name in ("broadcast_interruption", "broadcast_frame", "_call_event_handler", "_handle_user_transcription",
                 "start_ttfb_metrics", "stop_ttfb_metrics", "start_processing_metrics", "stop_processing_metrics",
                 "stop_all_metrics"):
        monkeypatch.setattr(s, name, nothing)
    monkeypatch.setattr(s, "create_task", lambda coro, name=None: asyncio.create_task(coro))
    s.on_answer_owed = owed
    s._api_session_ready = True
    return s


def _asked(s):
    return sum(isinstance(e, events.ResponseCreateEvent) for e in s.sent)


def _heard(s):
    return sum(isinstance(f, TTSAudioRawFrame) for f in s.pushed)


async def _turn(s, item, rid):
    await s._handle_evt_speech_started(_started(item))
    await s._handle_evt_speech_stopped(_stopped(item))
    await s._handle_evt_response_created(_created(rid))


@pytest.mark.asyncio
async def test_an_interruption_does_not_cancel_a_running_order(svc, monkeypatch):
    cancelled = []

    async def cancel(name):
        cancelled.append(name)

    async def tool(params):
        return None

    monkeypatch.setattr(svc, "_cancel_function_call", cancel)
    svc.register_function("climate", tool)
    await svc._handle_interruptions(InterruptionFrame())
    assert cancelled == []


@pytest.mark.asyncio
async def test_the_answer_a_noise_cut_is_asked_for_again(svc):
    await _turn(svc, "u1", "r1")
    await svc._handle_evt_speech_started(_started("n1"))
    await svc._handle_evt_response_done(_cut("r1"))
    await svc._handle_evt_speech_stopped(_stopped("n1"))
    await svc._handle_evt_response_created(_created("r2"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n1", ""))
    assert _asked(svc) == 0  # who spoke in u1 is not known yet, and r2 is still running
    await svc._handle_evt_response_done(_cut("r2"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Consigna veintidós."))
    assert _asked(svc) == 1
    assert svc.owed >= 1


@pytest.mark.asyncio
async def test_the_half_it_said_is_deleted_before_repeating(svc):
    await _turn(svc, "u1", "r1")
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Cámbiala a veintidós"))
    await svc._handle_evt_audio_delta(_audio("r1", "a1"))
    await svc._handle_evt_speech_started(_started("n1"))
    await svc._handle_evt_response_done(_cut("r1"))
    await svc._handle_evt_speech_stopped(_stopped("n1"))
    await svc._handle_evt_response_created(_created("r2"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n1", ""))
    await svc._handle_evt_response_done(_cut("r2"))
    deleted = [e.item_id for e in svc.sent if isinstance(e, events.ConversationItemDeleteEvent)]
    assert set(deleted) == {"n1", "a1"} and _asked(svc) == 1


@pytest.mark.asyncio
async def test_words_that_cut_the_answer_leave_it_cut(svc):
    await _turn(svc, "u1", "r1")
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Enciende la luz"))
    await svc._handle_evt_speech_started(_started("u2"))
    await svc._handle_evt_response_done(_cut("r1"))
    await svc._handle_evt_speech_stopped(_stopped("u2"))
    await svc._handle_evt_response_created(_created("r2"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u2", "no, déjalo"))
    await svc._handle_evt_response_done(_done("r2"))
    assert _asked(svc) == 0


@pytest.mark.asyncio
async def test_two_noises_in_a_row_repeat_the_answer_once(svc):
    await _turn(svc, "u1", "r1")
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Cuál es la consigna"))
    await svc._handle_evt_speech_started(_started("n1"))
    await svc._handle_evt_response_done(_cut("r1"))
    await svc._handle_evt_speech_stopped(_stopped("n1"))
    await svc._handle_evt_response_created(_created("r2"))
    await svc._handle_evt_speech_started(_started("n2"))
    await svc._handle_evt_response_done(_cut("r2"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n1", ""))
    assert _asked(svc) == 0
    await svc._handle_evt_speech_stopped(_stopped("n2"))
    await svc._handle_evt_response_created(_created("r3"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n2", ""))
    await svc._handle_evt_response_done(_cut("r3"))
    assert _asked(svc) == 1


@pytest.mark.asyncio
async def test_a_noise_before_the_question_repeats_nothing(svc):
    await _turn(svc, "n1", "r1")
    await svc._handle_evt_speech_started(_started("u1"))
    await svc._handle_evt_response_done(_cut("r1"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n1", ""))
    await svc._handle_evt_speech_stopped(_stopped("u1"))
    await svc._handle_evt_response_created(_created("r2"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Cómo está la luz"))
    await svc._handle_evt_response_done(_done("r2"))
    assert _asked(svc) == 0


@pytest.mark.asyncio
async def test_while_the_order_runs_its_result_brings_the_answer(svc):
    await _turn(svc, "u1", "r1")
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Consigna veintidós"))
    svc._open_function_calls.add("c1")
    await svc._handle_evt_speech_started(_started("n1"))
    await svc._handle_evt_response_done(_cut("r1"))
    await svc._handle_evt_speech_stopped(_stopped("n1"))
    await svc._handle_evt_response_created(_created("r2"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n1", ""))
    await svc._handle_evt_response_done(_cut("r2"))
    assert _asked(svc) == 0 and svc.owed >= 1
    await svc._handle_evt_response_created(_created("r3"))  # asked for with the result
    svc._open_function_calls.clear()
    await svc._handle_evt_response_done(_done("r3"))
    assert _asked(svc) == 0


@pytest.mark.asyncio
async def test_results_swallowed_by_the_answer_to_a_noise_are_answered(svc):
    await svc._handle_evt_speech_started(_started("n1"))
    svc._results_awaiting_response = True
    await svc._handle_evt_speech_stopped(_stopped("n1"))
    await svc._handle_evt_response_created(_created("r1"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n1", ""))
    await svc._handle_evt_response_done(_cut("r1"))
    assert _asked(svc) == 1


@pytest.mark.asyncio
async def test_the_answer_to_a_noise_is_never_heard(svc):
    await _turn(svc, "n1", "r1")
    svc.hold_answer_until_words()
    await svc._handle_evt_audio_delta(_audio("r1"))
    await svc._handle_evt_response_done(_done("r1"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("n1", ""))
    assert _heard(svc) == 0
    assert svc._response_active is False and svc._held_item is None


@pytest.mark.asyncio
async def test_the_answer_to_a_visitor_sounds_when_the_words_arrive(svc):
    await _turn(svc, "u1", "r1")
    svc.hold_answer_until_words()
    await svc._handle_evt_audio_delta(_audio("r1"))
    await svc._handle_evt_audio_delta(_audio("r1"))
    assert _heard(svc) == 0
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Qué hora es"))
    assert _heard(svc) == 2
    await svc._handle_evt_audio_delta(_audio("r1"))
    await svc._handle_evt_response_done(_done("r1"))
    assert _heard(svc) == 3 and svc._response_active is False


@pytest.mark.asyncio
async def test_a_late_transcript_does_not_keep_the_answer_waiting(svc):
    await _turn(svc, "u1", "r1")
    svc.hold_answer_until_words(wait=0.02)
    await svc._handle_evt_audio_delta(_audio("r1"))
    await svc._handle_evt_response_done(_done("r1"))
    await asyncio.sleep(0.06)
    assert _heard(svc) == 1 and svc._response_active is False


@pytest.mark.asyncio
async def test_a_long_turn_is_not_a_noise(svc):
    await _turn(svc, "u1", "r1")
    svc._speech_seconds = 3.0
    svc.hold_answer_until_words()
    await svc._handle_evt_audio_delta(_audio("r1"))
    assert _heard(svc) == 1


@pytest.mark.asyncio
async def test_talking_over_a_held_answer_drops_it(svc):
    await _turn(svc, "u1", "r1")
    svc.hold_answer_until_words()
    await svc._handle_evt_audio_delta(_audio("r1"))
    await svc._handle_evt_speech_started(_started("u2"))
    await svc._handle_evt_response_done(_cut("r1"))
    await svc.handle_evt_input_audio_transcription_completed(_transcript("u1", "Enciende"))
    assert _heard(svc) == 0 and svc._response_active is False
