"""Writes what the assistant heard and said to the log, so a bad answer can be read afterwards."""

from __future__ import annotations

from typing import Any, Callable

from loguru import logger


def registrar_conversacion(
    usuario: Any, asistente: Any, aparato: str, escribir: Callable[[str], None] = logger.info
) -> None:
    # in realtime mode the transcript arrives after the turn stops, with the message added to the context
    @usuario.event_handler("on_user_turn_message_added")
    async def _oido(_agregador, mensaje):
        texto = (getattr(mensaje, "content", "") or "").strip()
        if texto:
            escribir(f"Conversation {aparato} user: {texto}")

    @asistente.event_handler("on_assistant_turn_stopped")
    async def _dicho(_agregador, mensaje):
        texto = (getattr(mensaje, "content", "") or "").strip()
        if texto:
            corte = " (interrupted)" if getattr(mensaje, "interrupted", False) else ""
            escribir(f"Conversation {aparato} assistant{corte}: {texto}")
