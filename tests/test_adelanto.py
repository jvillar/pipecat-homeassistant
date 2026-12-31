import asyncio
import json
import sys
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"))

from app.va_pipecat import send_ahead  # noqa: E402
from app.va_pipecat_protocol import VaPipecatProtocol  # noqa: E402


class AdelantoTests(unittest.IsolatedAsyncioTestCase):
    async def test_manda_un_colchon_de_golpe_y_despues_al_ritmo_que_suena(self):
        salida = types.SimpleNamespace(_next_send_time=0, _send_interval=0.04)
        send_ahead(salida, 0.4)
        empieza = time.monotonic()
        for _ in range(10):
            await salida._write_audio_sleep()
        self.assertLess(time.monotonic() - empieza, 0.1)
        for _ in range(5):
            await salida._write_audio_sleep()
        self.assertAlmostEqual(time.monotonic() - empieza, 0.2, delta=0.08)

    async def test_pasado_medio_segundo_va_al_doble_y_no_todo_junto(self):
        salida = types.SimpleNamespace(_next_send_time=0, _send_interval=0.04)
        send_ahead(salida)
        empieza = time.monotonic()
        for _ in range(12):
            await salida._write_audio_sleep()
        self.assertLess(time.monotonic() - empieza, 0.1)
        for _ in range(10):
            await salida._write_audio_sleep()
        self.assertAlmostEqual(time.monotonic() - empieza, 0.2, delta=0.08)

    async def test_tras_un_silencio_vuelve_a_adelantarse(self):
        salida = types.SimpleNamespace(_next_send_time=0, _send_interval=0.04)
        send_ahead(salida, 0.2)
        for _ in range(5):
            await salida._write_audio_sleep()
        await asyncio.sleep(0.3)
        empieza = time.monotonic()
        for _ in range(5):
            await salida._write_audio_sleep()
        self.assertLess(time.monotonic() - empieza, 0.05)


class VentanaTests(unittest.TestCase):
    def test_avisa_de_que_alguien_habla_aunque_ya_escuchara(self):
        p = VaPipecatProtocol(lambda *a, **k: False)
        p.on_rtvi_message({"label": "rtvi-ai", "type": "bot-stopped-speaking"})
        self.assertEqual(p.current_phase, "listening")
        aviso = json.loads(p.on_rtvi_message({"label": "rtvi-ai", "type": "user-started-speaking"}))
        self.assertEqual(aviso["phase"], "listening")
        self.assertNotIn("follow_up", aviso)
