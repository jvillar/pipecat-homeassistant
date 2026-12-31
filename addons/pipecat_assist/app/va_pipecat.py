"""Pipecat transport adapter for the ESPHome ``va_pipecat`` component."""

from __future__ import annotations

import array
import asyncio
import json
import math
import sys
import time
from collections.abc import Awaitable, Callable
from typing import Any

from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    InterruptionWorkerFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

from app.va_pipecat_protocol import CLOSE_IF_SILENT, VaPipecatProtocol

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
CHANNELS = 1
OUTPUT_PACKET_BYTES = 1920  # 40 ms of mono PCM16 at 24 kHz
# a binary message that starts like this is not speech for the assistant: it is what the device heard just before waking
# up, sent so the panel can play what woke it. The mark alone means "that was all".
PRE_WAKE_MARK = b"\x00\x80PREW\xff\x7f"


class VaPipecatFrameSerializer(FrameSerializer):
    """Serialize raw PCM and compact conversation events for ESPHome."""

    def __init__(
        self,
        should_end_conversation: Callable[..., bool],
        *,
        follow_up_ms: int = 30000,
        follow_up_open_delay_ms: int = 80,
        wake_open_delay_ms: int = 0,
        playback_prebuffer_ms: int = 300,
        talk_over_known_voices: bool = False,
        browser_rtvi: bool = False,
    ):
        super().__init__(
            params=FrameSerializer.InputParams(ignore_rtvi_messages=False),
            name="VaPipecatFrameSerializer",
        )
        self.protocol = VaPipecatProtocol(
            should_end_conversation=should_end_conversation,
            input_sample_rate=INPUT_SAMPLE_RATE,
            output_sample_rate=OUTPUT_SAMPLE_RATE,
            channels=CHANNELS,
            follow_up_ms=follow_up_ms,
            follow_up_open_delay_ms=follow_up_open_delay_ms,
            wake_open_delay_ms=wake_open_delay_ms,
            playback_prebuffer_ms=playback_prebuffer_ms,
            talk_over_known_voices=talk_over_known_voices,
        )
        self._reset_audio_probe()
        self.browser_rtvi = browser_rtvi
        self.on_wake: Callable[[], None] | None = None
        self.on_pre_wake_audio: Callable[[bytes], None] | None = None
        # sends a message through the pipeline, for what has to reach the device later on
        self.send_later: Callable[[dict[str, Any]], Awaitable[None]] | None = None
        self._closing: asyncio.Task | None = None

    def _reset_audio_probe(self) -> None:
        self._probe_samples = 0
        self._probe_nonzero = 0
        self._probe_peak = 0
        self._probe_energy = 0
        self._probe_window = 0

    def _probe_input_audio(self, data: bytes) -> None:
        if self._probe_window >= 8:
            return

        samples = array.array("h")
        samples.frombytes(data)
        if sys.byteorder != "little":
            samples.byteswap()

        self._probe_samples += len(samples)
        for sample in samples:
            absolute = abs(sample)
            self._probe_peak = max(self._probe_peak, absolute)
            self._probe_nonzero += int(sample != 0)
            self._probe_energy += sample * sample

        if self._probe_samples < INPUT_SAMPLE_RATE:
            return

        rms = math.sqrt(self._probe_energy / self._probe_samples)
        nonzero_pct = 100.0 * self._probe_nonzero / self._probe_samples
        logger.debug(
            "ESPHome audio ingress window={}: samples={} rate={}Hz peak={} rms={:.1f} nonzero={:.1f}%",
            self._probe_window + 1,
            self._probe_samples,
            INPUT_SAMPLE_RATE,
            self._probe_peak,
            rms,
            nonzero_pct,
        )
        self._probe_window += 1
        self._probe_samples = 0
        self._probe_nonzero = 0
        self._probe_peak = 0
        self._probe_energy = 0

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio

        if isinstance(frame, InterruptionFrame):
            # The RTVI observer emits bot-interrupted for this same pipeline
            # event and has enough context to distinguish barge-in from an
            # explicit stop. Serializing both produced duplicate interrupts.
            return None

        if isinstance(frame, (EndFrame, CancelFrame)):
            return self.protocol.phase_message("idle", terminal=True)

        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            if self.browser_rtvi:
                return json.dumps({"type": "rtvi", "message": frame.message}, ensure_ascii=False)
            wordless = _is_wordless(frame.message)
            wire = self.protocol.on_rtvi_message(frame.message)
            if wordless and self.protocol.only_noise:
                self._close_when_time_is_over()
            return wire

        return None

    def _close_when_time_is_over(self) -> None:
        if self.send_later is None:
            return
        if self._closing is not None:
            self._closing.cancel()
        self._closing = asyncio.create_task(self._close_after(max(0.0, self.protocol.seconds_left()) + 0.05))

    async def _close_after(self, seconds: float) -> None:
        await asyncio.sleep(seconds)
        await self.send_later({"label": "rtvi-ai", "type": CLOSE_IF_SILENT})

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            if not data or len(data) % 2:
                return None
            if data.startswith(PRE_WAKE_MARK):
                if self.on_pre_wake_audio is not None:
                    self.on_pre_wake_audio(data[len(PRE_WAKE_MARK):])
                return None
            self._probe_input_audio(data)
            return InputAudioRawFrame(
                audio=data,
                sample_rate=INPUT_SAMPLE_RATE,
                num_channels=CHANNELS,
            )

        action = self.protocol.client_action(data)
        if action == "wake":
            self._reset_audio_probe()
            if self.on_wake is not None:
                self.on_wake()
        if action in {"interrupt", "stop"}:
            return InterruptionWorkerFrame()
        return None


def _is_wordless(message: Any) -> bool:
    if not isinstance(message, dict) or message.get("type") != "user-transcription":
        return False
    data = message.get("data") or {}
    return bool(data.get("final")) and not any(ch.isalnum() for ch in str(data.get("text") or ""))


def send_ahead(output: Any, seconds: float = 1.5) -> None:
    """Keep the device this many seconds of speech ahead, so that a late network is not heard as a cut.

    Below pipecat's three seconds without audio, after which it takes the answer as finished. Only the first half second
    goes at once and the rest at twice the speed: a small device that gets it all together may crackle.
    """

    async def wait() -> None:
        now = time.monotonic()
        output._next_send_time = max(now, output._next_send_time) + output._send_interval
        ahead = output._next_send_time - now
        await asyncio.sleep(max(0.0 if ahead <= 0.5 else output._send_interval / 2, ahead - seconds))

    output._write_audio_sleep = wait


def websocket_transport_params(
    should_end_conversation: Callable[..., bool],
    *,
    follow_up_ms: int = 30000,
    follow_up_open_delay_ms: int = 80,
    wake_open_delay_ms: int = 0,
    playback_prebuffer_ms: int = 300,
    talk_over_known_voices: bool = False,
    browser_rtvi: bool = False,
) -> FastAPIWebsocketParams:
    """Build the fixed PCM transport contract used by ESPHome satellites."""

    return FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_in_sample_rate=INPUT_SAMPLE_RATE,
        audio_in_channels=CHANNELS,
        audio_out_enabled=True,
        audio_out_sample_rate=OUTPUT_SAMPLE_RATE,
        audio_out_channels=CHANNELS,
        audio_out_10ms_chunks=4,
        audio_out_auto_silence=False,
        audio_out_end_silence_secs=0,
        serializer=VaPipecatFrameSerializer(
            should_end_conversation,
            follow_up_ms=follow_up_ms,
            follow_up_open_delay_ms=follow_up_open_delay_ms,
            wake_open_delay_ms=wake_open_delay_ms,
            playback_prebuffer_ms=playback_prebuffer_ms,
            talk_over_known_voices=talk_over_known_voices,
            browser_rtvi=browser_rtvi,
        ),
        fixed_audio_packet_size=OUTPUT_PACKET_BYTES,
        allowed_origins=[],
    )
