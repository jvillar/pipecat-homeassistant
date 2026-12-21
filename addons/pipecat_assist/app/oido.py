"""What the separate speech recognizer heard in the current turn.

The realtime model decides from the audio itself and can be sure of an order nobody gave ("enfría el despacho" taken as
"apaga el despacho"). A tool that changes things declares a field named `oido`; the model never sees it, and Pipecat fills
it with the recognizer's transcript so Home Assistant can check that the order matches what was actually said.
"""

from __future__ import annotations

import asyncio

CAMPO = "oido"


class OidoDeSesion:
    def __init__(self) -> None:
        self._texto = ""
        self._llegado = asyncio.Event()
        self._llegado.set()

    def turno_empieza(self) -> None:
        self._texto = ""
        self._llegado = asyncio.Event()

    def oido(self, texto: str) -> None:
        self._texto = (texto or "").strip()
        self._llegado.set()

    async def ultimo(self, espera: float = 2.0) -> str:
        """This turn's transcript; the tool call often arrives before it, so wait a little. "" if it never came."""

        try:
            await asyncio.wait_for(self._llegado.wait(), espera)
        except asyncio.TimeoutError:
            return ""
        return self._texto
