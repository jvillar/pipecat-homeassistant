"""Versioned wire protocol shared by Pipecat Assist and ESPHome satellites."""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

PROTOCOL_NAME = "va-pipecat"
PROTOCOL_VERSION = 1
USER_PHRASE_WORDS = 4
ASSISTANT_PHRASE_WORDS = 6
# how long the microphone waits for the first words after a wake, and for the answer to the assistant's own question
WAKE_WINDOW_MS = 8000
QUESTION_WINDOW_MS = 8000
# our own message, sent through the pipeline when the time to say something is over
CLOSE_IF_SILENT = "close-if-silent"


def _compact_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _encoded_text(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _merge_stream_text(previous: str, fragment: str) -> str:
    """Merge cumulative and tokenized transcript events without duplication."""

    previous = _normalize_text(previous)
    fragment = _normalize_text(fragment)
    if not fragment:
        return previous
    if not previous or fragment.startswith(previous):
        return fragment
    if previous.startswith(fragment) or previous.endswith(fragment):
        return previous
    if re.search(r"(?<!\w)" + re.escape(fragment) + r"(?!\w)", previous):
        return previous

    max_overlap = min(len(previous), len(fragment))
    for overlap in range(max_overlap, 0, -1):
        boundary = len(previous) - overlap
        if previous[-overlap:] == fragment[:overlap] and (
            boundary == 0 or not previous[boundary - 1].isalnum()
        ):
            return previous + fragment[overlap:]

    separator = "" if fragment[0] in ",.;:!?)]}" else " "
    return previous + separator + fragment


def _phrase_ready(text: str, emitted: str, word_limit: int) -> bool:
    if not text or text == emitted:
        return False
    if text.rstrip().endswith((".", "!", "?", ";", ":", "\n")):
        return True
    return len(text.split()) - len(emitted.split()) >= word_limit


@dataclass
class VaPipecatProtocol:
    """Track one ESPHome conversation and translate RTVI events to compact JSON."""

    should_end_conversation: Callable[..., bool]
    input_sample_rate: int = 16000
    output_sample_rate: int = 24000
    channels: int = 1
    follow_up_ms: int = 30000
    follow_up_open_delay_ms: int = 80
    wake_open_delay_ms: int = 0
    playback_prebuffer_ms: int = 300
    talk_over_known_voices: bool = False
    turn_id: int = 0
    active: bool = False
    stop_requested: bool = False
    current_phase: str = "idle"
    last_user_text: str = ""
    user_text: str = ""
    user_emitted_text: str = ""
    assistant_segments: list[str] = field(default_factory=list)
    assistant_text: str = ""
    assistant_emitted_text: str = ""
    assistant_priority: int = 0
    active_tool_calls: set[str] = field(default_factory=set)
    tool_start_pending: bool = False
    clock: Callable[[], float] = time.monotonic
    listen_until: float = 0.0
    # user turns whose transcript has not arrived yet
    unheard_turns: int = 0
    user_speaking: bool = False
    # the last turn was only noise and nothing has happened since
    only_noise: bool = False
    # a noise cut an answer that is on its way again
    answer_owed: bool = False
    # nothing else is for the assistant until it is called again
    deaf: bool = False

    def hello(self) -> str:
        """Return the server capability handshake."""

        return _compact_json(
            {
                "type": "hello",
                "protocol": PROTOCOL_NAME,
                "version": PROTOCOL_VERSION,
                "phase": self.current_phase,
                "audio": {
                    "format": "pcm_s16le",
                    "input_sample_rate": self.input_sample_rate,
                    "output_sample_rate": self.output_sample_rate,
                    "channels": self.channels,
                },
                "capabilities": {
                    "barge_in": True,
                    "interim_transcripts": True,
                    "server_phases": True,
                    "pre_wake_audio": 1,
                },
                "follow_up_ms": self.follow_up_ms,
                "follow_up_open_delay_ms": self.follow_up_open_delay_ms,
                "wake_open_delay_ms": self.wake_open_delay_ms,
                "playback_prebuffer_ms": self.playback_prebuffer_ms,
                "talk_over_known_voices": 1 if self.talk_over_known_voices else 0,
            }
        )

    def client_action(self, payload: str) -> str:
        """Apply one device control message and return its normalized action."""

        try:
            message = json.loads(payload)
        except (TypeError, ValueError, json.JSONDecodeError):
            return "invalid"
        if not isinstance(message, dict):
            return "invalid"

        message_type = str(message.get("type") or "").strip().lower()
        if message_type in {"start", "wake"}:
            self.turn_id += 1
            self.active = True
            self.stop_requested = False
            self.current_phase = "listening"
            self.last_user_text = ""
            self.user_text = ""
            self.user_emitted_text = ""
            self.assistant_segments.clear()
            self.assistant_text = ""
            self.assistant_emitted_text = ""
            self.assistant_priority = 0
            self.active_tool_calls.clear()
            self.tool_start_pending = False
            self.unheard_turns = 0
            self.user_speaking = False
            self.only_noise = False
            self.answer_owed = self.deaf = False
            self.listen_until = self.clock() + WAKE_WINDOW_MS / 1000
            return "wake"
        if message_type == "interrupt":
            self.stop_requested = False
            return "interrupt"
        if message_type in {"stop", "end"}:
            self.active = False
            self.stop_requested = True
            self.active_tool_calls.clear()
            self.tool_start_pending = False
            return "stop"
        if message_type == "flush":
            return "flush"
        if message_type in {"hello", "ping"}:
            return message_type
        return "unknown"

    def phase_message(self, phase: str, **extra: Any) -> str | None:
        """Return a phase transition only when it changes."""

        if phase == self.current_phase and not extra:
            return None
        self.current_phase = phase
        payload: dict[str, Any] = {
            "type": "phase",
            "phase": phase,
            "turn_id": self.turn_id,
        }
        payload.update(extra)
        return _compact_json(payload)

    def interrupt_message(self, reason: str) -> str:
        """Tell the device to drop queued assistant audio immediately."""

        return _compact_json(
            {
                "type": "interrupt",
                "reason": reason,
                "turn_id": self.turn_id,
            }
        )

    def error_message(self, code: str, message: str, recoverable: bool = True) -> str:
        """Encode an error without putting arbitrary text directly in JSON."""

        return _compact_json(
            {
                "type": "error",
                "code": code or "pipeline_error",
                "message_b64": _encoded_text(message),
                "recoverable": recoverable,
                "turn_id": self.turn_id,
            }
        )

    def transcript_message(
        self,
        role: str,
        text: str,
        final: bool,
        *,
        phase: str | None = None,
        **extra: Any,
    ) -> str | None:
        """Encode a non-empty live transcript."""

        clean = text.strip()
        if not clean:
            return None
        payload: dict[str, Any] = {
            "type": "transcript",
            "role": role,
            "final": final,
            "text_b64": _encoded_text(clean),
            "turn_id": self.turn_id,
        }
        if phase is not None:
            self.current_phase = phase
            payload["phase"] = phase
        payload.update(extra)
        return _compact_json(payload)

    def _wordless_turn(self) -> str | None:
        """A noise took the turn: nobody will answer it, so the device must not stay "thinking" with the mic open.

        It goes back to listening for what was left of the window; noises never extend it.
        """

        if self.unheard_turns or self.user_speaking or self.current_phase not in {"thinking", "listening"}:
            return None
        if self.active_tool_calls or self.tool_start_pending or self.assistant_text:
            return None
        if self.answer_owed:
            return self.phase_message("thinking")
        self.only_noise = True
        if self.seconds_left() <= 0:
            return self._close()
        return self.phase_message("listening")

    def owe_answer(self) -> None:
        """The answer that a noise cut is coming: the device must wait for it instead of closing."""

        self.answer_owed = True

    def stop_listening(self) -> None:
        """What is being said is not for the assistant: whatever comes next closes, also in the middle of a phrase."""

        self.deaf = True

    def seconds_left(self) -> float:
        return self.listen_until - self.clock()

    def _close(self) -> str:
        self.active = False
        self.only_noise = False
        self.current_phase = "idle"
        return self.interrupt_message("stopped")

    def on_rtvi_message(self, message: dict[str, Any]) -> str | None:
        """Translate one RTVI observer message to the satellite protocol."""

        if message.get("label") != "rtvi-ai":
            return None

        if self.deaf:
            return self._close() if self.active else None

        message_type = str(message.get("type") or "")
        data = message.get("data")
        data = data if isinstance(data, dict) else {}

        if message_type == CLOSE_IF_SILENT:
            return self._close() if self.only_noise and self.seconds_left() <= 0 else None

        if message_type in {"user-started-speaking", "vad-user-started-speaking"}:
            self.active = True
            self.stop_requested = False
            self.only_noise = False
            self.answer_owed = False
            if not self.user_speaking:
                self.user_speaking = True
                self.unheard_turns += 1
            self.user_text = ""
            self.user_emitted_text = ""
            self.assistant_segments.clear()
            self.assistant_text = ""
            self.assistant_emitted_text = ""
            self.assistant_priority = 0
            # said even if it was already listening: the device closes the follow-up window unless told that someone speaks
            return self.phase_message("listening", heard=True)

        if message_type in {"user-stopped-speaking", "vad-user-stopped-speaking"}:
            self.user_speaking = False
            return self.phase_message("thinking")

        if message_type == "user-identity":  # who is speaking, ready to be read on the screen
            return self.transcript_message("speaker", str(data.get("text") or ""), True)

        if message_type == "user-transcription":
            self.user_text = _merge_stream_text(
                self.user_text, str(data.get("text") or "")
            )
            final = bool(data.get("final"))
            if final:
                self.unheard_turns = max(0, self.unheard_turns - 1)
                if not any(ch.isalnum() for ch in str(data.get("text") or "")):
                    return self._wordless_turn()
                self.only_noise = False
                self.last_user_text = self.user_text
            if not final and not _phrase_ready(
                self.user_text,
                self.user_emitted_text,
                USER_PHRASE_WORDS,
            ):
                return None
            if self.user_text == self.user_emitted_text:
                return None
            self.user_emitted_text = self.user_text
            return self.transcript_message("user", self.user_text, final)

        if message_type in {
            "bot-llm-started",
            "bot-tts-started",
        }:
            return self.phase_message("thinking")

        if message_type == "llm-function-call-started":
            self.tool_start_pending = True
            return self.phase_message("thinking")

        if message_type == "llm-function-call-in-progress":
            tool_call_id = str(data.get("tool_call_id") or "").strip()
            if tool_call_id:
                self.active_tool_calls.add(tool_call_id)
            self.tool_start_pending = False
            return self.phase_message("thinking")

        if message_type == "llm-function-call-stopped":
            tool_call_id = str(data.get("tool_call_id") or "").strip()
            if tool_call_id:
                self.active_tool_calls.discard(tool_call_id)
            else:
                self.active_tool_calls.clear()
            self.tool_start_pending = False
            return self.phase_message("thinking")

        if message_type == "bot-started-speaking":
            self.unheard_turns = 0
            self.only_noise = False
            self.answer_owed = False
            return self.phase_message("speaking")

        if message_type in {
            "bot-output",
            "bot-transcription",
            "bot-tts-text",
            "bot-llm-text",
        }:
            text = str(data.get("text") or "").strip()
            priority = {
                "bot-output": 4,
                "bot-transcription": 3,
                "bot-tts-text": 2,
                "bot-llm-text": 1,
            }[message_type]
            if not text or priority < self.assistant_priority:
                return None
            if self.assistant_segments and self.assistant_segments[-1] == text:
                return None
            if (
                priority > self.assistant_priority
                and self.assistant_text
                and not (
                    self.assistant_text.startswith(text) or text in self.assistant_text
                )
            ):
                self.assistant_text = ""
                self.assistant_segments.clear()
            self.assistant_priority = max(self.assistant_priority, priority)
            self.assistant_segments.append(text)
            self.assistant_text = _merge_stream_text(self.assistant_text, text)
            if not _phrase_ready(
                self.assistant_text,
                self.assistant_emitted_text,
                ASSISTANT_PHRASE_WORDS,
            ):
                return None
            self.assistant_emitted_text = self.assistant_text
            return self.transcript_message("assistant", self.assistant_text, False)

        if message_type == "bot-interrupted":
            self.active_tool_calls.clear()
            self.tool_start_pending = False
            if self.stop_requested:
                self.current_phase = "idle"
                return self.interrupt_message("stopped")
            self.current_phase = "listening"
            return self.interrupt_message("barge_in")

        if message_type == "bot-stopped-speaking":
            if self.active_tool_calls or self.tool_start_pending:
                return self.phase_message("thinking")
            assistant_text = self.assistant_text
            terminal = self.stop_requested or self.should_end_conversation(
                self.last_user_text,
                assistant_text,
            )
            self.active = not terminal
            self.stop_requested = False
            next_phase = "thanks" if terminal else "listening"
            question = assistant_text.rstrip(" »\"").endswith("?")
            window = max(self.follow_up_ms, QUESTION_WINDOW_MS) if question and self.follow_up_ms else self.follow_up_ms
            self.listen_until = self.clock() + (window + self.follow_up_open_delay_ms) / 1000
            phase_extra = {"terminal": True} if terminal else {"follow_up": True, "follow_up_ms": window}
            if assistant_text and assistant_text != self.assistant_emitted_text:
                self.assistant_emitted_text = assistant_text
                return self.transcript_message(
                    "assistant",
                    assistant_text,
                    True,
                    phase=next_phase,
                    **phase_extra,
                )
            if terminal:
                return self.phase_message("thanks", terminal=True)
            return self.phase_message("listening", **phase_extra)

        if message_type in {"error", "error-response"}:
            return self.error_message(
                str(data.get("code") or message_type),
                str(
                    data.get("message") or data.get("error") or "Pipecat pipeline error"
                ),
            )

        return None
