"""What the separate speech recognizer heard in the current turn.

The realtime model decides from the audio itself and can be sure of an order nobody gave ("enfría el despacho" taken as
"apaga el despacho"). A tool that changes things declares a field named `oido`; the model never sees it, and Pipecat fills
it with the recognizer's transcript so Home Assistant can check that the order matches what was actually said.
"""

from __future__ import annotations

import asyncio
import time
from typing import Callable

CAMPO = "oido"
CAMPO_ANTES = "antes"
# an answer to the assistant's own question makes sense only this soon after it
RESPUESTA_S = 30.0


class OidoDeSesion:
    def __init__(self, reloj: Callable[[], float] = time.monotonic) -> None:
        self._texto = ""
        self._reloj = reloj
        self._pedido = ""
        self._preguntado = float("-inf")
        self.antes = _Antes(self)
        self._llegado = asyncio.Event()
        self._llegado.set()

    def turno_empieza(self) -> None:
        self.antes.turno_empieza()
        self._texto = ""
        self._llegado = asyncio.Event()

    def oido(self, texto: str) -> None:
        self._texto = (texto or "").strip()
        self._llegado.set()
        if self._texto:
            self._pedido = f"{self.pendiente()} {self._texto}".strip()

    def dice(self, texto: str) -> None:
        """What the assistant answered: only a question leaves the request open for the next turn."""

        pregunta = (texto or "").rstrip(" »\"").endswith("?")
        self._preguntado = self._reloj() if pregunta else float("-inf")

    def pendiente(self) -> str:
        return self._pedido if self._reloj() - self._preguntado < RESPUESTA_S else ""

    async def ultimo(self, espera: float = 2.0) -> str:
        """This turn's transcript; the tool call often arrives before it, so wait a little. "" if it never came."""

        try:
            await asyncio.wait_for(self._llegado.wait(), espera)
        except asyncio.TimeoutError:
            return ""
        return self._texto


class _Antes:
    """What was asked before the assistant's question, so "yes, that one" can be checked against it. "" otherwise."""

    def __init__(self, sesion: OidoDeSesion) -> None:
        self._sesion = sesion
        self._valor = ""

    def turno_empieza(self) -> None:
        self._valor = self._sesion.pendiente()

    async def ultimo(self) -> str:
        return self._valor
