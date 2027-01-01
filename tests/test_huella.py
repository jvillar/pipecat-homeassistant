"""Who is speaking: the voiceprint of each turn against the enrolled people."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from app.huella import AnilloDeAudio, HablanteDeSesion, Huellas, seguir_hablantes  # noqa: E402


def _voz(direccion: list[float]):
    """A fake extractor: the 'voiceprint' is the first samples of the audio, so tests choose it."""

    def extraer(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        return np.array(direccion, dtype=np.float32)

    return extraer


class AnilloDeAudioTests(unittest.TestCase):
    def test_recorta_el_audio_entre_dos_instantes(self):
        anillo = AnilloDeAudio(segundos=10)
        for i in range(5):
            anillo.guardar(bytes([i]) * 320, 16000, cuando=100.0 + i * 0.01)
        audio, sr = anillo.recorte(100.015, 100.035)
        self.assertEqual(sr, 16000)
        self.assertEqual(audio, bytes([2]) * 320 + bytes([3]) * 320)

    def test_olvida_lo_que_pasa_de_su_duracion(self):
        anillo = AnilloDeAudio(segundos=1)
        anillo.guardar(b"\x01\x00" * 160, 16000, cuando=10.0)
        anillo.guardar(b"\x02\x00" * 160, 16000, cuando=12.0)
        audio, _ = anillo.recorte(0, 20)
        self.assertEqual(audio, b"\x02\x00" * 160)


class HuellasTests(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.carpeta = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def _huellas(self, direccion=(1.0, 0.0)):
        return Huellas(self.carpeta, extractor=_voz(list(direccion)))

    def test_sin_personas_es_desconocida(self):
        h = self._huellas()
        self.assertEqual(h.identificar(np.array([1.0, 0.0]))["seguridad"], "desconocida")

    def test_segura_dudosa_y_desconocida_segun_los_umbrales(self):
        h = self._huellas()
        h.aprender("José", np.array([1.0, 0.0]))
        segura = h.identificar(np.array([1.0, 0.1]))
        self.assertEqual((segura["persona"], segura["seguridad"]), ("José", "segura"))
        dudosa = h.identificar(np.array([0.5, 1.0]))
        self.assertEqual((dudosa["persona"], dudosa["seguridad"]), ("José", "dudosa"))
        lejos = h.identificar(np.array([0.0, 1.0]))
        self.assertEqual((lejos["persona"], lejos["seguridad"]), ("", "desconocida"))

    def test_elige_la_persona_mas_parecida(self):
        h = self._huellas()
        h.aprender("José", np.array([1.0, 0.0]))
        h.aprender("Fabiola", np.array([0.0, 1.0]))
        self.assertEqual(h.identificar(np.array([0.1, 1.0]))["persona"], "Fabiola")

    def test_la_huella_es_la_media_de_sus_frases_y_se_guarda(self):
        h = self._huellas()
        h.aprender("José", np.array([1.0, 0.0]))
        h.aprender("José", np.array([0.0, 1.0]))
        otra = self._huellas()
        self.assertEqual(otra.personas(), {"José": 2})
        s = otra.identificar(np.array([1.0, 1.0]))
        self.assertGreater(s["similitudes"]["José"], 0.99)

    def test_las_huellas_de_otro_modelo_no_valen(self):
        h = self._huellas()
        h.aprender("Ana", np.array([1.0, 0.0]))
        with mock.patch("app.huella.MODELO", Path("/otro.onnx")):
            self.assertEqual(h.personas(), {})
            self.assertEqual(h.identificar(np.array([1.0, 0.0]))["persona"], "")
        self.assertEqual(h.personas(), {"Ana": 1})

    def test_olvidar_borra_a_la_persona(self):
        h = self._huellas()
        h.aprender("José", np.array([1.0, 0.0]))
        h.olvidar("José")
        self.assertEqual(self._huellas().personas(), {})

    def test_el_alta_toma_las_siguientes_frases_de_esa_pantalla(self):
        h = self._huellas()
        h.aprender_siguientes("pantalla_despacho", "Fabiola", 2)
        self.assertEqual(h.alta_pendiente("pantalla_salon"), None)
        self.assertEqual(h.alta_pendiente("pantalla_despacho"), "Fabiola")
        h.alta_hecha("pantalla_despacho")
        h.alta_hecha("pantalla_despacho")
        self.assertEqual(h.alta_pendiente("pantalla_despacho"), None)


class HablanteDeSesionTests(unittest.TestCase):
    def test_da_quien_habla_en_este_turno(self):
        async def caso():
            h = HablanteDeSesion()
            h.turno_empieza()
            asyncio.get_running_loop().call_later(0.05, h.listo, {"persona": "José", "seguridad": "segura"})
            return json.loads(await h.ultimo(espera=1.0))

        self.assertEqual(asyncio.run(caso()), {"persona": "José", "seguridad": "segura"})

    def test_sin_resultado_es_desconocida(self):
        async def caso():
            h = HablanteDeSesion()
            h.turno_empieza()
            return json.loads(await h.ultimo(espera=0.05))

        self.assertEqual(asyncio.run(caso()), {"persona": "", "seguridad": "desconocida"})


class _Agregador:
    def __init__(self):
        self.manejadores = {}

    def event_handler(self, nombre):
        def poner(f):
            self.manejadores[nombre] = f
            return f

        return poner


class SeguirHablantesTests(unittest.TestCase):
    def setUp(self):
        self.dir = TemporaryDirectory()
        self.carpeta = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def _turno(self, huellas, aparato="pantalla_despacho", texto="Enciende la luz.", otro_turno_antes_del_texto=False,
               nadie=None):
        async def caso():
            usuario = _Agregador()
            anillo = AnilloDeAudio(segundos=30)
            hablante = HablanteDeSesion()
            seguir_hablantes(usuario, anillo, huellas, hablante, aparato, escribir=lambda _l: None, nadie=nadie)
            await usuario.manejadores["on_user_turn_started"](usuario, None)
            ahora = time.monotonic()
            for i in range(50):
                anillo.guardar(b"\x10\x00" * 320, 16000, cuando=ahora - 0.5 + i * 0.01)
            await usuario.manejadores["on_user_turn_stopped"](usuario, None, None)  # as pipecat: strategy, message
            resultado = json.loads(await hablante.ultimo(espera=2.0))
            if otro_turno_antes_del_texto:  # the transcript can arrive after the next turn started (21-12, «Gracias»)
                await usuario.manejadores["on_user_turn_started"](usuario, None)
            await usuario.manejadores["on_user_turn_message_added"](usuario, SimpleNamespace(content=texto))
            await asyncio.sleep(0.05)
            return resultado

        return asyncio.run(caso())

    def test_identifica_al_terminar_el_turno(self):
        h = Huellas(self.carpeta, extractor=_voz([1.0, 0.0]))
        h.aprender("José", np.array([1.0, 0.0]))
        self.assertEqual(self._turno(h)["persona"], "José")

    def test_avisa_cuando_no_se_parece_a_nadie(self):
        for voz, avisos in (([1.0, 0.0], 0), ([0.0, 1.0], 1)):
            h = Huellas(self.carpeta, extractor=_voz(voz))
            h.aprender("Ana", np.array([1.0, 0.0]))
            avisado = []
            self._turno(h, nadie=lambda: avisado.append(1))
            self.assertEqual(len(avisado), avisos)

    def test_el_turno_de_alta_aprende_la_voz(self):
        h = Huellas(self.carpeta, extractor=_voz([0.0, 1.0]))
        h.aprender_siguientes("pantalla_despacho", "Fabiola", 1)
        self._turno(h)
        self.assertEqual(h.personas(), {"Fabiola": 1})

    def test_guarda_la_frase_con_su_texto_solo_si_se_pide(self):
        h = Huellas(self.carpeta, extractor=_voz([1.0, 0.0]))
        self._turno(h)
        self.assertEqual(list((self.carpeta / "turnos").glob("*.wav")), [])
        h.ajustar(guardar_dias=2)
        self._turno(h, texto="¿Dónde está el coche?")
        wavs = list((self.carpeta / "turnos").glob("*.wav"))
        self.assertEqual(len(wavs), 1)
        datos = json.loads(wavs[0].with_suffix(".json").read_text())
        self.assertEqual(datos["texto"], "¿Dónde está el coche?")
        self.assertEqual(datos["aparato"], "pantalla_despacho")

    def test_guarda_la_frase_aunque_su_texto_llegue_empezada_la_siguiente(self):
        h = Huellas(self.carpeta, extractor=_voz([1.0, 0.0]))
        h.ajustar(guardar_dias=2)
        self._turno(h, texto="Gracias", otro_turno_antes_del_texto=True)
        self.assertEqual(len(list((self.carpeta / "turnos").glob("*.wav"))), 1)

    def test_borra_las_frases_guardadas_mas_viejas_que_su_plazo(self):
        h = Huellas(self.carpeta, extractor=_voz([1.0, 0.0]))
        h.ajustar(guardar_dias=1)
        turnos = self.carpeta / "turnos"
        turnos.mkdir()
        viejo = turnos / "viejo.wav"
        viejo.write_bytes(b"")
        antiguo = time.time() - 2 * 86400
        import os

        os.utime(viejo, (antiguo, antiguo))
        h.limpiar_turnos()
        self.assertFalse(viejo.exists())


class ComprobarTests(unittest.TestCase):
    def test_comprobar_calcula_una_huella_de_prueba_y_dice_su_tamano(self):
        with TemporaryDirectory() as d:
            h = Huellas(Path(d), extractor=_voz([3.0, 4.0]))
            r = h.comprobar()
        self.assertEqual(r["dimension"], 2)
        self.assertIn("milisegundos", r)
