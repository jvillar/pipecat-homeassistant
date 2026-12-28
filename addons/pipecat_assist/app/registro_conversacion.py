"""Writes what the assistant heard and said to the log, so a bad answer can be read afterwards."""

from __future__ import annotations

from typing import Any, Callable

from loguru import logger
from pipecat.frames.frames import BotStartedSpeakingFrame, ErrorFrame, Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class Vigia(FrameProcessor):
    """Tells the notebook when the reply starts to sound and when something breaks."""

    def __init__(self, apuntes: Any):
        super().__init__()
        self._apuntes = apuntes

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.UPSTREAM:
            if isinstance(frame, BotStartedSpeakingFrame):
                self._apuntes.habla()
            elif isinstance(frame, ErrorFrame):
                self._apuntes.nota("error", str(frame.error))
        await self.push_frame(frame, direction)


def registrar_conversacion(
    usuario: Any,
    asistente: Any,
    aparato: str,
    escribir: Callable[[str], None] = logger.info,
    oido: Any = None,
    apuntes: Any = None,
) -> None:
    """`oido` (an OidoDeSesion) also keeps each turn's transcript for the tools that check it; `apuntes` (the panel's
    notebook) keeps the whole request."""

    @usuario.event_handler("on_user_turn_started")
    async def _empieza(_agregador, _estrategia):
        if oido is not None:
            oido.turno_empieza()
        if apuntes is not None:
            apuntes.empieza()

    @usuario.event_handler("on_user_turn_stopped")
    async def _termina(_agregador, _estrategia, _mensaje=None):
        if apuntes is not None:
            apuntes.termina()

    # in realtime mode the transcript arrives after the turn stops, with the message added to the context
    @usuario.event_handler("on_user_turn_message_added")
    async def _oido(_agregador, mensaje):
        texto = (getattr(mensaje, "content", "") or "").strip()
        if oido is not None:
            oido.oido(texto)
        if apuntes is not None:
            apuntes.oye(texto)
        if texto:
            escribir(f"Conversation {aparato} user: {texto}")

    @asistente.event_handler("on_assistant_turn_stopped")
    async def _dicho(_agregador, mensaje):
        texto = (getattr(mensaje, "content", "") or "").strip()
        if texto:
            if oido is not None:
                oido.dice(texto)
            if apuntes is not None:
                apuntes.dice(texto, bool(getattr(mensaje, "interrupted", False)))
            corte = " (interrupted)" if getattr(mensaje, "interrupted", False) else ""
            escribir(f"Conversation {aparato} assistant{corte}: {texto}")
