"""Cutting the assistant by talking: only a known voice cuts the reply.

With the screen's mic open while the assistant speaks, the server's voice
detector also fires on the TV, on visitors and on the assistant's own echo.
Talk over the reply (and just after it, while the screen still plays its
buffer) starts a user turn only if its voiceprint is someone enrolled; anything
else is discarded: no answer, and its words leave the conversation.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_start.external_user_turn_start_strategy import ExternalUserTurnStartStrategy

from app.huella import ADELANTO_INICIO_S, AnilloDeAudio, Huellas

ESPERA_S = 0.8
# The screen plays its buffer (600 ms) after the bot stops sending, so its echo outlives BotStoppedSpeakingFrame.
COLA_S = 1.5
MINIMO_S = 0.3
QUIEN_CORTA = ("segura", "dudosa")


class CorteConVozConocida(ExternalUserTurnStartStrategy):
    def __init__(
        self,
        anillo: AnilloDeAudio,
        huellas: Huellas,
        llm: Callable[[], Any],
        aparato: str,
        *,
        espera: float = ESPERA_S,
        reloj: Callable[[], float] = time.monotonic,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._anillo = anillo
        self._huellas = huellas
        self._llm = llm
        self._aparato = aparato
        self._espera = espera
        self._reloj = reloj
        self._hablando = False
        self._hasta = 0.0
        self._inicio = 0.0
        self._pendiente: asyncio.Task | None = None

    def _respondiendo(self) -> bool:
        return self._hablando or self._reloj() < self._hasta

    async def process_frame(self, frame: Frame) -> ProcessFrameResult:
        if isinstance(frame, BotStartedSpeakingFrame):
            self._hablando = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._hablando = False
            self._hasta = self._reloj() + COLA_S
        elif isinstance(frame, ProposedUserStartedSpeakingFrame) and self._respondiendo():
            self._inicio = self._reloj() - ADELANTO_INICIO_S
            self._cancelar_pendiente()
            self._pendiente = asyncio.create_task(self._juzgar_tras_espera())
            return ProcessFrameResult.STOP
        elif isinstance(frame, ProposedUserStoppedSpeakingFrame) and self._pendiente is not None:
            # A phrase shorter than the wait: judge what there is, so a known voice still opens (and closes) its turn.
            self._cancelar_pendiente()
            await self._juzgar()
            return ProcessFrameResult.CONTINUE
        return await super().process_frame(frame)

    def _cancelar_pendiente(self) -> None:
        if self._pendiente is not None and not self._pendiente.done():
            self._pendiente.cancel()
        self._pendiente = None

    async def _juzgar_tras_espera(self) -> None:
        await asyncio.sleep(self._espera)
        self._pendiente = None
        await self._juzgar()

    async def _juzgar(self) -> None:
        resultado = await self._identificar()
        quien = resultado.get("persona") or "?"
        if resultado.get("persona") and resultado.get("seguridad") in QUIEN_CORTA:
            logger.info("Talk-over {}: {} {} cuts the reply", self._aparato, quien, resultado.get("similitudes", {}))
            await self.trigger_user_turn_started()
            return
        logger.info("Talk-over {}: {} {} discarded", self._aparato, quien, resultado.get("similitudes", {}))
        llm = self._llm()
        if llm is not None:
            await llm.discard_user_turn()

    async def _identificar(self) -> dict:
        audio, sr = self._anillo.recorte(self._inicio, self._reloj())
        if not sr or len(audio) < sr * 2 * MINIMO_S:
            return {"persona": "", "seguridad": "desconocida"}
        try:
            huella = await asyncio.to_thread(self._huellas.huella, audio, sr)
        except Exception as err:  # a missing model must not break the conversation
            logger.warning("Voiceprint failed: {}", err)
            return {"persona": "", "seguridad": "desconocida"}
        return self._huellas.identificar(huella)

    async def cleanup(self):
        self._cancelar_pendiente()
        await super().cleanup()
