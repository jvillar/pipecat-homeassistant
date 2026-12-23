"""Cutting the assistant by talking: only a known voice cuts the reply."""

from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from pipecat.frames.frames import (  # noqa: E402
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
)
from pipecat.turns.types import ProcessFrameResult  # noqa: E402

from app.corte import CorteConVozConocida  # noqa: E402
from app.huella import AnilloDeAudio, Huellas  # noqa: E402

JOSE = [1.0, 0.0, 0.0]
TELE = [0.0, 1.0, 0.0]


class _Reloj:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class _Llm:
    def __init__(self):
        self.descartes = 0

    async def discard_user_turn(self):
        self.descartes += 1


class CorteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.dir = TemporaryDirectory()
        self.voz = {"v": JOSE}
        self.huellas = Huellas(Path(self.dir.name), extractor=lambda audio, sr: np.array(self.voz["v"], dtype=np.float32))
        self.huellas.aprender("José", np.array(JOSE, dtype=np.float32))
        self.reloj = _Reloj()
        self.anillo = AnilloDeAudio(segundos=10)
        self.llm = _Llm()
        self.corte = CorteConVozConocida(self.anillo, self.huellas, lambda: self.llm, "pantalla", espera=0.01, reloj=self.reloj)
        self.inicios = []

        async def _inicio(_estrategia, params):
            self.inicios.append(params.enable_interruptions)

        self.corte.add_event_handler("on_user_turn_started", _inicio)

    async def asyncTearDown(self):
        self.dir.cleanup()

    def _hablar(self, segundos=1.5):
        for i in range(int(segundos * 50)):
            self.anillo.guardar(b"\x01\x00" * 320, 16000, cuando=self.reloj.t - segundos + i * 0.02)

    async def _sobre_la_respuesta(self, voz):
        await self.corte.process_frame(BotStartedSpeakingFrame())
        self.voz["v"] = voz
        self._hablar()
        resultado = await self.corte.process_frame(ProposedUserStartedSpeakingFrame())
        await asyncio.sleep(0.05)
        return resultado

    async def test_with_the_assistant_quiet_any_voice_starts_a_turn_as_before(self):
        self.voz["v"] = TELE
        resultado = await self.corte.process_frame(ProposedUserStartedSpeakingFrame())
        self.assertEqual(resultado, ProcessFrameResult.STOP)
        self.assertEqual(self.inicios, [True])

    async def test_a_known_voice_over_the_reply_cuts_it(self):
        await self._sobre_la_respuesta(JOSE)
        self.assertEqual(self.inicios, [True])
        self.assertEqual(self.llm.descartes, 0)

    async def test_an_unknown_voice_over_the_reply_is_discarded(self):
        await self._sobre_la_respuesta(TELE)
        self.assertEqual(self.inicios, [])
        self.assertEqual(self.llm.descartes, 1)

    async def test_just_after_the_reply_the_voice_is_still_judged(self):
        await self.corte.process_frame(BotStartedSpeakingFrame())
        await self.corte.process_frame(BotStoppedSpeakingFrame())
        self.reloj.t += 0.5
        self.voz["v"] = TELE
        self._hablar()
        await self.corte.process_frame(ProposedUserStartedSpeakingFrame())
        await asyncio.sleep(0.05)
        self.assertEqual(self.inicios, [])
        self.assertEqual(self.llm.descartes, 1)

    async def test_well_after_the_reply_any_voice_starts_a_turn(self):
        await self.corte.process_frame(BotStartedSpeakingFrame())
        await self.corte.process_frame(BotStoppedSpeakingFrame())
        self.reloj.t += 5
        self.voz["v"] = TELE
        await self.corte.process_frame(ProposedUserStartedSpeakingFrame())
        self.assertEqual(self.inicios, [True])

    async def test_a_short_known_phrase_ending_before_the_verdict_still_cuts(self):
        self.corte = CorteConVozConocida(self.anillo, self.huellas, lambda: self.llm, "pantalla", espera=5, reloj=self.reloj)
        inicios = []

        async def _inicio(_estrategia, params):
            inicios.append(params.enable_interruptions)

        self.corte.add_event_handler("on_user_turn_started", _inicio)
        await self.corte.process_frame(BotStartedSpeakingFrame())
        self.voz["v"] = JOSE
        self._hablar(0.6)
        await self.corte.process_frame(ProposedUserStartedSpeakingFrame())
        await self.corte.process_frame(ProposedUserStoppedSpeakingFrame())
        self.assertEqual(inicios, [True])

    async def test_silence_too_short_to_judge_is_discarded(self):
        await self.corte.process_frame(BotStartedSpeakingFrame())
        self.voz["v"] = JOSE
        await self.corte.process_frame(ProposedUserStartedSpeakingFrame())
        await asyncio.sleep(0.05)
        self.assertEqual(self.inicios, [])
        self.assertEqual(self.llm.descartes, 1)


if __name__ == "__main__":
    unittest.main()
