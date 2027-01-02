"""The text engine, with an ear, a head, a voice and a house that are not real."""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from app import cerebro as c  # noqa: E402
from app.cerebro_openai import DE_FUERA_MAX, Decision, Encontrado, OpenAI, PeticionRechazada, _para_decir  # noqa: E402
from pipecat.audio.vad.vad_analyzer import VADState  # noqa: E402
from pipecat.frames.frames import (  # noqa: E402
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection  # noqa: E402

VOZ, NADA = b"\x01\x00" * 160, b"\x00\x00" * 160  # 10 ms each
FIN = 0.12  # after the detector's own silence


class Detector:
    def set_sample_rate(self, hz):
        pass

    async def analyze_audio(self, audio):
        return VADState.SPEAKING if audio[0] else VADState.QUIET


class IA:
    """Hears what it is told to hear: the answer to each phrase is a decision, a list of them or an error."""

    def __init__(self, oye=(), decide=(), tarda=0.0, tarda_voz=0.0):
        self.a_oir, self.a_decidir, self.tarda, self.tarda_voz = list(oye), list(decide), tarda, tarda_voz
        self.audios, self.entradas, self.instrucciones, self.dicho = [], [], [], []
        self.buscado, self.fuera, self.tarda_fuera = [], Encontrado("Ganó el Cádiz.", "marca.com"), 0.05
        self.sin_pista = None  # what it hears without the names of the house: the same, unless told otherwise

    async def calienta(self):
        pass

    async def cierra(self):
        pass

    async def oye(self, audio, hz, palabras):
        if self.audios and audio is self.audios[-1]:  # the same phrase again, without the names
            await asyncio.sleep(self.tarda)
            if isinstance(self.sin_pista, Exception):
                raise self.sin_pista
            return self.oido if self.sin_pista is None else self.sin_pista
        self.audios.append(audio)
        self.oido = oido = self.a_oir.pop(0) if len(self.a_oir) > 1 else self.a_oir[0]
        await asyncio.sleep(self.tarda)
        return oido

    async def decide(self, instrucciones, conversacion, herramientas):
        self.entradas.append([(x.get("role") or x["type"], x.get("content") or x.get("output") or x["name"]) for x in conversacion])
        self.instrucciones.append(instrucciones)
        r = self.a_decidir.pop(0) if len(self.a_decidir) > 1 else self.a_decidir[0]
        if isinstance(r, Exception):
            raise r
        return r

    async def habla(self, texto, estilo=""):
        self.dicho.append(texto)
        await asyncio.sleep(self.tarda_voz)
        yield b"\x01\x00" * 480  # 20 ms


    async def busca(self, pregunta, instrucciones, sitio):
        self.buscado.append((pregunta, instrucciones, sitio))
        await asyncio.sleep(self.tarda_fuera)
        if isinstance(self.fuera, Exception):
            raise self.fuera
        return self.fuera


class Hogar:
    def __init__(self, hace=(), cae=False, tarda=0.0):
        self.hace, self.cae, self.tarda, self.mandado, self.habla = list(hace), cae, tarda, [], []

    async def cierra(self):
        pass

    async def contexto(self, habla=""):
        if self.cae:
            raise httpx.ConnectError("no")
        self.habla.append(habla)
        return {"instrucciones": "Regla", "estado": "Todo apagado", "palabras": ["Casa", "Lámpara"], "herramientas": [], "frases": {"fallo": "Repite"}}

    async def actua(self, herramienta, argumentos, habla, turno):
        await asyncio.sleep(self.tarda)
        self.mandado.append((herramienta, argumentos, habla, turno))
        return self.hace.pop(0)


def orden(nombre="actuar", **argumentos):
    return Decision(llamadas=[(nombre, argumentos)])


class CerebroTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        c.MEMORIAS.clear()

    def monta(self, ia, casa, **mas):
        self.salen = []
        self.ia, self.casa = ia, casa
        self.cerebro = c.Cerebro(ia, casa, Detector(), "pantalla", fin_de_frase=FIN + c.SILENCIO_CORTO_S, **mas)

        async def empuja(frame, direction=FrameDirection.DOWNSTREAM):
            self.salen.append(frame)

        self.cerebro.push_frame = empuja
        self.addAsyncCleanup(self.cerebro._cierra)

    async def oye(self, *trozos):
        for t in trozos:
            await self.cerebro._oye(t)

    async def frase(self, voz=VOZ * 1):
        await self.oye(voz, NADA)

    async def acaba(self, segundos=1.5):
        async def quieto():
            while self.cerebro._atenciones or self.cerebro._sueltas:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(quieto(), segundos)

    def tipos(self, *clases):
        return [type(f) for f in self.salen if isinstance(f, clases)]

    def textos(self):
        return [f.text for f in self.salen if isinstance(f, TranscriptionFrame)]

    async def test_una_orden_se_cumple_y_se_dice_lo_que_dice_la_casa(self):
        self.monta(IA(["Enciende la lámpara"], [orden(ordenes=[1])]), Hogar([{"decir": "Encendida", "hecho": "lámpara: apagada → encendida"}]))
        await self.frase()
        await self.acaba()
        self.assertEqual(self.casa.mandado, [("actuar", {"ordenes": [1]}, "", 1)])
        self.assertEqual(self.ia.dicho, ["Encendida"])
        self.assertEqual(self.ia.instrucciones, ["Regla\nTodo apagado"])
        self.assertEqual(
            list(c.MEMORIAS["pantalla"].hilo),
            [{"role": "user", "content": "Enciende la lámpara"}, {"role": "developer", "content": "lámpara: apagada → encendida"},
             {"role": "assistant", "content": "Encendida"}],
        )
        self.assertEqual(
            self.tipos(UserStartedSpeakingFrame, UserStoppedSpeakingFrame, TranscriptionFrame, TTSTextFrame, TTSAudioRawFrame),
            [UserStartedSpeakingFrame, UserStoppedSpeakingFrame, TranscriptionFrame, TTSTextFrame, TTSAudioRawFrame],
        )

    async def test_la_voz_se_prepara_mientras_la_casa_obedece_y_solo_vale_si_dice_lo_mismo(self):
        for casa, dicho in (("Encendida", ["Encendida"]), ("La lámpara no responde", ["Encendida", "La lámpara no responde"])):
            c.MEMORIAS.clear()
            self.monta(IA(["Enciende la lámpara"], [orden(decir="Encendida")], tarda_voz=0.15), Hogar([{"decir": casa, "hecho": "x"}], tarda=0.1))
            await self.frase()
            await self.acaba()
            self.assertEqual(self.ia.dicho, dicho)
            self.assertEqual([f.text for f in self.salen if isinstance(f, TTSTextFrame)], [casa])
            self.assertEqual(c.MEMORIAS["pantalla"].hilo[-1]["content"], casa)

    async def test_una_pausa_no_corta_la_frase_ni_ordena_nada(self):
        self.monta(IA(["Apaga todas", "Apaga todas menos la lámpara"], [orden(a=1), orden(a=2)]), Hogar([{"decir": "Hecho", "hecho": "x"}]))
        await self.frase()
        await asyncio.sleep(FIN / 2)
        await self.frase()
        await self.acaba()
        self.assertEqual([m[1] for m in self.casa.mandado], [{"a": 2}])
        self.assertGreater(len(self.ia.audios[1]), len(self.ia.audios[0]))
        self.assertEqual(self.textos(), ["Apaga todas menos la lámpara"])
        self.assertEqual(len(self.tipos(UserStartedSpeakingFrame)), 1)

    async def test_lo_que_se_anade_mientras_piensa_se_junta(self):
        self.monta(IA(["Pon la cocina", "Pon la cocina a veinte"], [orden(a=2)], tarda=0.2), Hogar([{"decir": "Hecho", "hecho": "x"}]))
        await self.frase()
        await asyncio.sleep(0.16)  # told as finished, still thinking
        self.assertEqual(self.tipos(UserStoppedSpeakingFrame), [UserStoppedSpeakingFrame])
        await self.frase()
        await self.acaba()
        self.assertEqual(len(self.casa.mandado), 1)
        self.assertEqual(self.textos(), ["Pon la cocina a veinte"])
        self.assertEqual(
            self.tipos(UserStartedSpeakingFrame, UserStoppedSpeakingFrame),
            [UserStartedSpeakingFrame, UserStoppedSpeakingFrame] * 2,
        )

    async def test_otra_frase_mientras_se_cumple_la_primera_espera_su_turno(self):
        self.monta(
            IA(["Enciende la lámpara", "Y la cocina"], [orden(a=1), orden(a=2)]),
            Hogar([{"decir": "Uno", "hecho": "1"}, {"decir": "Dos", "hecho": "2"}], tarda=0.1),
        )
        await self.frase()
        await asyncio.sleep(FIN + 0.03)
        await self.frase()
        await self.acaba()
        self.assertEqual([(m[1]["a"], m[3]) for m in self.casa.mandado], [(1, 1), (2, 2)])
        self.assertEqual(self.ia.entradas[1][:3], [("user", "Enciende la lámpara"), ("developer", "1"), ("assistant", "Uno")])

    async def test_lo_que_no_va_con_ella_no_se_dice_ni_se_recuerda(self):
        self.monta(IA(["Y marcó un gol"], [orden("ignorar", motivo="la tele")]), Hogar())
        await self.frase()
        await self.acaba()
        self.assertEqual((self.ia.dicho, self.textos(), list(c.MEMORIAS["pantalla"].hilo)), ([], [""], []))
        self.assertEqual(c.MEMORIAS["pantalla"].turno, 0)

    async def test_lo_ajeno_tras_contestar_cierra_la_escucha(self):
        cerrada = []
        nota = ("developer", c.SIN_NOMBRE)
        di = Decision(texto="Son las ocho")
        self.monta(IA(["¿Qué hora es?", "Ya acabé", "Otra cosa"], [di, orden("ignorar"), di]), Hogar(), al_cerrar=lambda: cerrada.append(1))
        await self.frase()
        await self.acaba()
        self.assertNotIn(nota, self.ia.entradas[0])
        await self.frase()
        await asyncio.sleep(FIN / 2)
        await self.acaba()
        self.assertEqual(self.ia.entradas[1][-2:], [nota, ("user", "Ya acabé")])
        self.assertEqual(cerrada, [1])
        await self.frase()  # until the device closes the microphone
        await self.acaba()
        self.assertEqual(len(self.ia.entradas), 2)
        self.cerebro.despierta()
        await self.frase()
        await self.acaba()
        self.assertNotIn(nota, self.ia.entradas[2])
        self.assertEqual(len(self.ia.dicho), 2)

    async def test_tras_una_pregunta_suya_o_un_alexa_lo_ajeno_no_cierra(self):
        cerrada = []
        self.monta(IA(["Enciende", "Oye, mamá"], [Decision(texto="¿Cuál?"), orden("ignorar")]), Hogar(), al_cerrar=lambda: cerrada.append(1))
        await self.frase()
        await self.acaba()
        await self.frase()
        await self.acaba()
        self.monta(IA(["La tele"], [orden("ignorar")]), Hogar(), al_cerrar=lambda: cerrada.append(1))
        await self.frase()
        await self.acaba()
        self.assertEqual(cerrada, [])

    async def test_ruido(self):
        for oido in ("", " . ", "Casa, lámpara, casa, lámpara, casa."):
            self.monta(IA([oido], [orden()]), Hogar())
            await self.cerebro._prepara()
            await self.frase()
            await self.acaba()
            self.assertEqual((self.ia.entradas, self.ia.dicho, self.textos()), ([], [], [""]), oido)

    async def test_alexa_calla_la_respuesta_pero_lo_ordenado_se_termina(self):
        self.monta(IA(["Enciende la lámpara"], [orden(a=1)]), Hogar([{"decir": "Encendida", "hecho": "lámpara: encendida"}], tarda=0.15))
        await self.frase()
        await asyncio.sleep(FIN + 0.05)
        self.cerebro.despierta()
        await self.acaba()
        self.assertEqual(len(self.casa.mandado), 1)
        self.assertEqual(self.ia.dicho, [])
        self.assertIn({"role": "developer", "content": "lámpara: encendida"}, c.MEMORIAS["pantalla"].hilo)

    async def test_alexa_antes_de_ordenar_lo_tira(self):
        self.monta(IA(["Enciende la lámpara"], [orden(a=1)]), Hogar())
        await self.frase()
        self.cerebro.despierta()
        await self.acaba()
        self.assertEqual((self.casa.mandado, self.ia.dicho), ([], []))

    async def test_si_la_cortan_recuerda_solo_lo_que_se_oyo(self):
        self.assertEqual(c._hasta("uno dos tres cuatro", 1.0, 2.0), "uno dos")
        self.monta(IA(["Hola"], [Decision(texto="uno dos tres")], tarda_voz=0.3), Hogar())
        await self.frase()
        await asyncio.sleep(FIN + 0.1)
        self.cerebro._start_interruption = lambda: asyncio.sleep(0)  # Pipecat's own queues are not running here
        await self.cerebro.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await self.acaba()
        self.assertEqual([x["role"] for x in c.MEMORIAS["pantalla"].hilo], ["user"])
        self.assertFalse(self.cerebro._hablando)

    PERMISO = {"decir": "Voy a mirarlo.", "hecho": "se busca", "busca": {
        "pregunta": "¿Quién ganó?", "sitio": {"country": "ES"}, "instrucciones": "Breve", "espera": 0.5, "nada": "No lo encuentro."}}

    def pregunta_fuera(self, **mas):
        self.monta(IA(["¿Quién ganó?"], [orden("buscar", pregunta="¿Quién ganó?", cerca=False)], **mas), Hogar([self.PERMISO]))

    async def test_lo_de_internet_se_dice_sin_volver_por_la_cabeza(self):
        self.pregunta_fuera()
        await self.frase()
        await self.acaba(3)
        self.assertEqual(self.ia.buscado, [("¿Quién ganó?", "Breve", {"country": "ES"})])
        self.assertEqual(self.ia.dicho, ["Voy a mirarlo.", "Ganó el Cádiz."])
        self.assertEqual(len(self.ia.entradas), 1)
        self.assertEqual([f.text for f in self.salen if isinstance(f, TTSTextFrame)], ["Voy a mirarlo.", "Ganó el Cádiz. (marca.com)"])
        self.assertEqual(len([f for f in self.salen if isinstance(f, c.TTSStoppedFrame)]), 1)
        self.assertEqual([x["content"] for x in list(c.MEMORIAS["pantalla"].hilo)[2:]], ["Voy a mirarlo.", c.DE_FUERA, "Ganó el Cádiz."])

    async def test_si_internet_falla_o_tarda_lo_dice(self):
        for fuera, tarda in ((PeticionRechazada("x"), 0), (Encontrado(""), 0), (Encontrado("Tarde"), 5)):
            c.MEMORIAS.clear()
            self.pregunta_fuera()
            self.ia.fuera, self.ia.tarda_fuera = fuera, tarda
            await self.frase()
            await self.acaba(3)
            self.assertEqual(self.ia.dicho[-1], "No lo encuentro.")

    async def test_el_silencio_llega_hasta_que_la_respuesta_puede_sonar(self):
        self.pregunta_fuera(tarda_voz=0.5)
        self.ia.tarda_fuera = 0.3
        await self.frase()
        await self.acaba(4)
        texto = next(i for i, f in enumerate(self.salen) if isinstance(f, TTSTextFrame) and "Cádiz" in f.text)
        antes = [f for f in self.salen[:texto] if isinstance(f, TTSAudioRawFrame) and not any(f.audio)]
        self.assertGreaterEqual(len(antes), 2)
        self.assertTrue(any(self.salen[texto + 1].audio))

    async def test_mientras_busca_sigue_sonando_silencio_y_se_puede_callar(self):
        self.pregunta_fuera()
        self.ia.tarda_fuera = 0.4
        await self.frase()
        await asyncio.sleep(FIN + 0.2)
        self.assertGreaterEqual(sum(not any(f.audio) for f in self.salen if isinstance(f, TTSAudioRawFrame)), 2)
        self.cerebro.despierta()
        await self.acaba()
        self.assertEqual(self.ia.dicho, ["Voy a mirarlo."])
        self.assertNotIn("Ganó", str(c.MEMORIAS["pantalla"].hilo))

    async def test_mientras_habla_no_se_oye_a_si_misma(self):
        self.monta(IA(["Hola"], [Decision(texto="Buenas")], tarda_voz=0.4), Hogar())
        await self.frase()
        await asyncio.sleep(FIN + 0.08)
        await self.frase()
        await self.acaba()
        self.assertEqual(len(self.ia.audios), 1)

    async def test_un_dato_da_otra_vuelta_y_no_sin_fin(self):
        dato = {"decir": "", "hecho": "gasto", "dato": "Ayer 12 kWh"}
        self.monta(IA(["¿Cuánto gasté?"], [orden("historial"), Decision(texto="Doce")]), Hogar([dato]))
        await self.frase()
        await self.acaba()
        self.assertEqual(self.ia.dicho, ["Doce"])
        self.assertEqual(
            self.ia.entradas[1],
            [("user", "¿Cuánto gasté?"), ("function_call", "historial"), ("function_call_output", "Ayer 12 kWh")],
        )
        self.assertEqual(c.MEMORIAS["pantalla"].hilo[1], {"role": "developer", "content": "Ayer 12 kWh"})
        c.MEMORIAS.clear()
        self.monta(IA(["¿Cuánto gasté?"], [orden("historial")]), Hogar([dato, dato, dato]))
        await self.frase()
        await self.acaba()
        self.assertEqual((len(self.casa.mandado), self.ia.dicho), (c.VUELTAS, ["Repite"]))

    async def test_si_algo_falla_lo_dice_y_no_ordena_despues(self):
        self.monta(IA(["Hola"], [PeticionRechazada("500")]), Hogar())
        await self.frase()
        await self.acaba()
        self.assertEqual(self.ia.dicho, ["Repite"])
        self.monta(IA(["Hola"], [orden(a=1)]), Hogar(cae=True))
        await self.frase()
        await self.acaba()
        self.assertEqual((self.ia.dicho, self.casa.mandado), ([c.SIN_CASA], []))

    async def test_avisa_si_tarda_y_se_rinde_sin_actuar_tarde(self):
        self.monta(IA(["Hola"], [orden(a=1)], tarda=0.6), Hogar(), plazos=(0.4, 0.6))
        await self.frase()
        await self.acaba()
        self.assertEqual(self.ia.dicho, ["Repite"])
        self.assertEqual(self.casa.mandado, [])
        primero = next(f for f in self.salen if isinstance(f, OutputAudioRawFrame))
        self.assertNotIsInstance(primero, TTSAudioRawFrame)  # the device would take it for the answer

    async def test_el_microfono_se_cierra_a_media_frase(self):
        self.monta(IA(["Enciende"], [Decision(texto="¿El qué?")]), Hogar())
        self.cerebro._vigila = asyncio.create_task(self.cerebro._vigila_el_audio())
        await self.oye(VOZ)
        await asyncio.sleep(c.SIN_AUDIO_S + 0.3)
        await self.acaba()
        self.assertEqual(self.ia.dicho, ["¿El qué?"])

    async def test_la_frase_empieza_antes_de_que_se_note_la_voz_y_no_es_infinita(self):
        self.monta(IA(["Hola"], [Decision(texto="Hola")]), Hogar())
        await self.oye(*[NADA] * 200)
        await self.oye(VOZ)
        self.assertAlmostEqual(len(self.cerebro._frase.audio) / 32000, c.ANTES_S, delta=0.02)
        await self.oye(*[VOZ] * int(c.FRASE_MAX_S * 100 + 5))
        self.assertIsNotNone(self.cerebro._frase.callado)

    async def test_quien_no_para_de_hablar_no_la_tiene_escuchando(self):
        for llamada, tope in ((True, c.FRASE_MAX_S), (False, c.FRASE_SIN_NOMBRE_MAX_S)):
            self.monta(IA(["Y luego fuimos a cenar"], [orden("ignorar", motivo="charla")]), Hogar())
            self.cerebro._ha_contestado = not llamada
            await self.oye(*[VOZ] * int(tope * 100 - 20))
            self.assertIsNone(self.cerebro._frase.callado)
            await self.oye(*[VOZ] * 40)
            frase = self.cerebro._frase
            self.assertIsNotNone(frase.callado)
            largo = len(frase.audio)
            await self.oye(*[VOZ] * 200)  # goes on without a pause: what was heard is settled, not started again
            self.assertEqual(len(frase.audio), largo)
            await self.acaba()
            self.assertEqual(len(self.ia.audios), 1)
            self.assertEqual(self.cerebro._cerrada, not llamada)

    async def test_dos_voces_a_la_vez_no_se_recortan(self):
        for entra, sale in ((1000, 16000), (16000, 32000)):
            x = np.frombuffer(c.a_tope(np.array([entra, -entra // 2, 0], dtype=np.int16).tobytes()), dtype=np.int16)
            self.assertEqual(list(x), [sale, -sale // 2, 0])
        self.assertEqual(c.a_tope(b""), b"")

    async def test_tras_preguntar_se_sabe_que_viene_la_respuesta(self):
        self.monta(IA(["Enciende", "La de la entrada"], [Decision(texto="¿Cuál?"), Decision(texto="Hecho")]), Hogar())
        await self.frase()
        await self.acaba()
        await self.frase()
        await self.acaba()
        self.assertEqual(self.ia.entradas[1][-2], ("developer", c.SIN_NOMBRE + c.PREGUNTO))

    async def test_la_memoria_caduca(self):
        ahora = [1000.0]
        m = c.Memoria()
        m.al_dia(ahora[0])
        m.apunta("user", "Hola")
        m.al_dia(ahora[0] + c.MEMORIA_S - 1)
        self.assertEqual(len(m.hilo), 1)
        m.al_dia(ahora[0] + 2 * c.MEMORIA_S)
        self.assertEqual(len(m.hilo), 0)

    async def test_solo_se_dice_quien_habla_si_la_voz_es_segura(self):
        for seguridad, dicho in (("segura", "Ana"), ("dudosa", "")):
            guardado = []
            self.monta(
                IA(["Hola"], [Decision(texto="Hola")]), Hogar(), firma=lambda a, hz, s=seguridad: {"persona": "Ana", "seguridad": s},
                al_terminar=lambda *x: guardado.append(x),
            )
            await self.frase()
            await self.acaba()
            self.assertEqual(self.casa.habla, [dicho])
            self.assertEqual(guardado[0][2:], ("Hola", {"persona": "Ana", "seguridad": seguridad}))

    def test_lo_que_se_inventa_el_oido(self):
        casa = ["Alexa", "Salón", "Aseo 1", "Techo"]
        for con, sin, inventa in (
            ("Alexa, enciende el Salón.", "Déjame pasar.", True), ("Aseo 1.", "Eso.", True), ("Alexa.", "", True),
            ("Apaga la luz del Salón.", "apaga la luz del salon", False), ("El Techo.", "El pecho.", False),
            ("A 23.", "A veintitrés.", False), ("Hola.", "Ola", False),
        ):
            self.assertEqual(c.se_lo_inventa(con, sin, casa), inventa, con)

    async def test_una_orden_que_nadie_ha_dicho_no_se_cumple(self):
        for sin_pista, mandado in (("Déjame pasar", 0), ("enciende la lampara", 1), (httpx.ReadTimeout("no"), 1)):
            self.monta(IA(["Enciende la Lámpara"], [orden()]), Hogar([{"decir": "Encendida", "hecho": "x"}]))
            self.ia.sin_pista = sin_pista
            self.cerebro.despierta()  # the names of the house arrive
            await asyncio.sleep(0.01)
            await self.frase()
            await self.acaba()
            self.assertEqual(len(self.casa.mandado), mandado)
            c.MEMORIAS.clear()

    async def test_sin_llamarla_solo_mandan_las_voces_conocidas(self):
        mira = Decision(llamadas=[("ensenar", {"vista": "x", "decir": "Ahí va"})])
        for similitudes, llamada, decide, mandado in (
            ({"Ana": 0.25}, False, orden(), 0), ({"Ana": 0.25, "Luis": 0.6}, False, orden(), 1), ({"Ana": 0.25}, True, orden(), 1),
            ({}, False, orden(), 1), ({"Ana": 0.25}, False, mira, 1),
        ):
            firma = {"persona": "", "seguridad": "desconocida", "similitudes": similitudes}
            self.monta(IA(["Enciende la lámpara"], [decide]), Hogar([{"decir": "Hecho", "hecho": "x"}]), firma=lambda a, hz, f=firma: dict(f))
            self.cerebro._ha_contestado = not llamada
            await self.frase()
            await self.acaba()
            self.assertEqual(len(self.casa.mandado), mandado, (similitudes, llamada))
            c.MEMORIAS.clear()

    async def test_la_pantalla_sabe_quien_cree_que_habla(self):
        for seguridad, parecido, dice in (("segura", 0.834, "Ana, 83 %"), ("dudosa", 0.43, "¿Ana?, 43 %"), ("desconocida", -0.1, "No te conozco la voz, 0 %")):
            firma = {"persona": "Ana", "seguridad": seguridad, "similitudes": {"Ana": parecido, "Luis": -0.2}}
            self.monta(IA(["Hola"], [Decision(texto="Hola")]), Hogar(), firma=lambda a, hz, f=firma: dict(f))
            await self.frase()
            await self.acaba()
            self.assertEqual([f.message["data"]["text"] for f in self.salen if isinstance(f, OutputTransportMessageUrgentFrame)], [dice])

    # talking over the answer: each voice is the value of its samples, and its voiceprint a direction

    ELLA, ANA, TELE = 9, 1, 5

    def con_ana_de_alta(self, oye, decide):
        """Ana is enrolled. The level says whose voice it is; over half a window of hers sounds like her."""

        def firma(audio, hz):
            x = np.frombuffer(audio, np.int16)
            ana = float((x == self.ANA * 1000).sum()) / max(1, int((x > 0).sum()))
            return {"persona": "", "seguridad": "desconocida", "similitudes": {"Ana": 0.7 * ana}}

        igual = mock.patch.object(c, "a_tope", lambda audio: (np.frombuffer(audio, np.int16) * 1000).astype(np.int16).tobytes())
        igual.start()
        self.addCleanup(igual.stop)
        self.ANA, self.TELE = 2, 3
        self.monta(IA(oye, decide), Hogar(), firma=firma)

    @staticmethod
    def ruido(quien, segundos):
        return [bytes([quien, 0, 0, 0]) * 80] * int(segundos * 100)

    async def test_lo_de_otros_no_llega_al_oido(self):
        self.con_ana_de_alta(["Apaga la luz"], [Decision(texto="Vale")])
        await self.oye(*self.ruido(self.ANA, 3), *self.ruido(self.TELE, 1.2), NADA)
        await self.acaba()
        oido = np.frombuffer(self.ia.audios[0], np.int16)
        self.assertGreater((oido == 2000).sum() / 8000, 2.9)
        self.assertLess((oido == 3000).sum() / 8000, 1.0)

    async def test_no_espera_a_que_calle_la_tele(self):
        self.con_ana_de_alta(["Apaga la luz"], [Decision(texto="Vale")])
        for t in [*self.ruido(self.ANA, 3), *self.ruido(self.TELE, 6)]:
            await self.cerebro._oye(t)
            await asyncio.sleep(0.001)
            if self.ia.audios:
                break
        self.assertTrue(self.ia.audios)
        await self.acaba()
        self.assertEqual(self.textos(), ["Apaga la luz"])

    async def test_si_llama_un_desconocido_se_le_oye_entero(self):
        self.con_ana_de_alta(["Apaga la luz"], [Decision(texto="Vale")])
        await self.oye(*self.ruido(self.TELE, 2), *self.ruido(self.ANA, 2), NADA)
        await self.acaba()
        self.assertGreater(len(self.ia.audios[0]) / 32000, 3.9)

    def encima(self, oye, decide, **mas):
        """A device with the microphone open while it speaks. Ana calls; the long answer leaves time to talk over it."""

        def firma(audio, hz):
            v = [0.0] * 10
            for b in audio[:: 320]:
                v[b] += 1.0
            v[0] = 0.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            return {"persona": "", "seguridad": "desconocida", "huella": np.array(v) / n}

        ia = IA(oye, decide)

        async def habla(texto, estilo=""):
            ia.dicho.append(texto)
            yield bytes([self.ELLA, 0]) * (24000 * 3)

        ia.habla = habla
        igual = mock.patch.object(c, "a_tope", lambda audio: audio)  # here the level says whose voice it is
        igual.start()
        self.addCleanup(igual.stop)
        self.monta(ia, Hogar(), firma=firma, encima=True, **mas)

    @staticmethod
    def voz(quien, segundos):
        return [bytes([quien, 0]) * 160] * int(segundos * 100)

    async def pregunta_y_le_contesta(self):
        await self.oye(*self.voz(self.ANA, 1), NADA)
        await asyncio.sleep(FIN + 0.1)
        self.assertTrue(self.cerebro._hablando)

    async def despacio(self, trozos):
        for t in trozos:
            await self.cerebro._oye(t)
            await asyncio.sleep(0.0005)

    async def test_la_corta_quien_le_ha_preguntado(self):
        self.encima(["¿Qué tiempo hace?", "No, mañana"], [Decision(texto="uno dos tres cuatro"), Decision(texto="Llueve")])
        await self.pregunta_y_le_contesta()
        await self.despacio([*self.voz(0, 1), *self.voz(self.ANA, 1.5)])
        self.assertFalse(self.cerebro._hablando)
        self.assertEqual(self.tipos(InterruptionFrame), [InterruptionFrame])
        self.assertGreater(len(self.cerebro._frase.audio) / 32000, 1.4)  # not one word of it is lost
        await self.oye(NADA)
        await asyncio.sleep(FIN + 0.1)
        self.assertEqual(self.ia.entradas[1][-2:], [("developer", c.CORTADA), ("user", "No, mañana")])
        self.assertEqual(self.ia.dicho, ["uno dos tres cuatro", "Llueve"])
        self.assertEqual(len(self.tipos(UserStartedSpeakingFrame)), 2)

    async def test_lo_que_decia_ella_no_entra_en_la_frase(self):
        self.encima(["¿Qué tiempo hace?", "No, mañana"], [Decision(texto="uno dos tres cuatro")])
        await self.pregunta_y_le_contesta()
        await self.despacio([*self.voz(self.ELLA, 2), *self.voz(self.ANA, 1.5)])
        self.assertFalse(self.cerebro._hablando)
        audio = bytes(self.cerebro._frase.audio)[::2]
        self.assertGreater(audio.count(self.ANA) / 16000, 1.4)
        self.assertLess(audio.count(self.ELLA) / 16000, 0.6)

    async def test_una_palabra_suelta_tambien_la_corta(self):
        self.encima(["¿Qué tiempo hace?", "Para"], [Decision(texto="uno dos tres cuatro"), Decision(texto="")])
        await self.pregunta_y_le_contesta()
        await self.despacio([*self.voz(0, 0.5), *self.voz(self.ANA, 0.5), NADA])
        await asyncio.sleep(0.05)
        self.assertFalse(self.cerebro._hablando)
        await self.acaba()
        self.assertEqual(self.textos(), ["¿Qué tiempo hace?", "Para", ""])

    async def test_ni_otra_voz_ni_su_eco_ni_un_golpe_la_cortan(self):
        for quien, segundos in ((self.TELE, 2), (self.ELLA, 2), (self.ANA, 0.2)):
            self.encima(["¿Qué tiempo hace?"], [Decision(texto="uno dos tres cuatro")])
            await self.pregunta_y_le_contesta()
            await self.despacio([*self.voz(0, 0.5), *self.voz(quien, segundos), NADA])
            await asyncio.sleep(0.05)
            self.assertTrue(self.cerebro._hablando, quien)
            self.assertEqual(len(self.ia.audios), 1)
            self.cerebro.despierta()

    async def test_si_la_frase_que_la_ha_cortado_es_de_otro_no_se_le_hace_caso(self):
        self.encima(["¿Qué tiempo hace?", "Enciende la lámpara"], [Decision(texto="uno dos tres cuatro"), orden()])
        await self.pregunta_y_le_contesta()
        await self.despacio([*self.voz(0, 0.5), *self.voz(self.ANA, 1)])
        self.assertFalse(self.cerebro._hablando)
        await self.despacio([*self.voz(self.TELE, 4), NADA])
        await self.acaba()
        self.assertEqual(self.casa.mandado, [])
        self.assertEqual(self.textos(), ["¿Qué tiempo hace?", ""])

    async def test_con_otro_alexa_manda_la_voz_de_quien_llama(self):
        self.encima(["¿Qué tiempo hace?"], [Decision(texto="uno dos tres cuatro")])
        await self.pregunta_y_le_contesta()
        self.cerebro.despierta()
        await asyncio.sleep(0.01)
        self.assertEqual(len(self.cerebro._voces), 0)
        await self.oye(NADA, *self.voz(self.TELE, 1), NADA)
        await asyncio.sleep(FIN + 0.1)
        self.assertTrue(self.cerebro._hablando)
        await self.despacio([*self.voz(0, 0.5), *self.voz(self.ANA, 1.5)])
        self.assertTrue(self.cerebro._hablando)

    async def test_lo_que_queda_por_sonar_en_la_pantalla_no_es_una_frase(self):
        self.encima(["¿Qué tiempo hace?"], [Decision(texto="uno")])
        await self.pregunta_y_le_contesta()
        await self.acaba(4)
        self.assertFalse(self.cerebro._hablando)
        await self.oye(*self.voz(self.ELLA, 0.5), NADA)
        self.assertIsNone(self.cerebro._frase)
        self.cerebro._cola_hasta = 0.0
        await self.oye(*self.voz(self.TELE, 0.5))
        self.assertIsNotNone(self.cerebro._frase)


class CasaTests(unittest.IsolatedAsyncioTestCase):
    async def test_pregunta_por_la_pantalla_con_su_nombre_y_saca_la_respuesta(self):
        pedido = []

        def hace(request):
            pedido.append((request.url.path, request.url.query, json.loads(request.content)))
            return httpx.Response(200, json={"changed_states": [], "service_response": {"decir": "Hecho"}})

        casa = c.Casa("http://ha/core/api/", "llave", "pantalla_cocina", transport=httpx.MockTransport(hace))
        self.assertEqual(await casa.actua("actuar", {"a": 1}, "Ana", 3), {"decir": "Hecho"})
        self.assertEqual(
            pedido,
            [("/core/api/services/pantallas/voz_actuar", b"return_response",
              {"pantalla": "pantalla-cocina", "herramienta": "actuar", "argumentos": {"a": 1}, "habla": "Ana", "turno": 3})],
        )


class ArranqueTests(unittest.IsolatedAsyncioTestCase):
    async def salen(self, *tamanos):
        async def voz():
            for n in tamanos:
                yield bytes(n)

        return [len(x) async for x in c._con_arranque(voz())]

    async def test_no_suelta_la_primera_migaja_sola(self):
        self.assertEqual(await self.salen(4800, 9600, 9600, 960), [24000, 960])

    async def test_una_respuesta_cortisima_suena_entera(self):
        self.assertEqual(await self.salen(4800, 960), [5760])


class OpenAITests(unittest.IsolatedAsyncioTestCase):
    def cliente(self, contesta, **mas):
        self.pedido = []

        def hace(request):
            self.pedido.append(request)
            r = contesta(len(self.pedido))
            if isinstance(r, Exception):
                raise r
            return r

        return OpenAI("llave", modelo="m", modelo_oido="o", modelo_voz="v", voz="marin", idioma="es-ES", transport=httpx.MockTransport(hace), **mas)

    async def test_oye_con_idioma_y_nombres(self):
        ia = self.cliente(lambda n: httpx.Response(200, json={"text": " Hola "}))
        self.assertEqual(await ia.oye(b"\0\0" * 100, 16000, ["Lámpara", "Baño"]), "Hola")
        cuerpo = self.pedido[0].content
        self.assertEqual(cuerpo.count(b'name="keywords[]"'), 2)
        self.assertIn(b'name="languages[]"\r\n\r\nes\r\n', cuerpo)
        self.assertIn(b"RIFF", cuerpo)

    async def test_busca_solo_manda_la_pregunta(self):
        texto = {"type": "output_text", "text": "Ganó el **Cádiz**. ([marca.com](https://www.marca.com/x?utm=1))",
                 "annotations": [{"type": "url_citation", "url": "https://www.marca.com/x?utm=1"}]}
        ia = self.cliente(lambda n: httpx.Response(200, json={"output": [{"type": "web_search_call"}, {"type": "message", "content": [texto]}]}))
        self.assertEqual(await ia.busca("¿Quién ganó?", "Breve", {"country": "ES"}), Encontrado("Ganó el Cádiz.", "marca.com"))
        cuerpo = json.loads(self.pedido[0].content)
        self.assertEqual((cuerpo["input"], cuerpo["instructions"], [t["type"] for t in cuerpo["tools"]]), ("¿Quién ganó?", "Breve", ["web_search"]))

    def test_lo_que_viene_de_fuera_se_puede_decir(self):
        self.assertEqual(_para_decir("- Uno ([a](http://a.es/1), [b](http://b.es)).\n- Dos, en [el País](http://c.es) (https://d.es)."), "Uno. Dos, en el País.")
        self.assertEqual(_para_decir("Abre a las 9:30 (hora local)."), "Abre a las 9:30 (hora local).")
        self.assertLessEqual(len(_para_decir("Una frase larga. " * 90)), DE_FUERA_MAX)

    async def test_decide(self):
        salida = {"output": [{"type": "reasoning"}, {"type": "function_call", "name": "actuar", "arguments": '{"a": 1}'},
                             {"type": "message", "content": [{"type": "output_text", "text": "Hola"}]}]}
        ia = self.cliente(lambda n: httpx.Response(200, json=salida), rapido=True)
        d = await ia.decide("i", [{"role": "user", "content": "x"}], [])
        self.assertEqual((d.llamadas, d.texto), ([("actuar", {"a": 1})], "Hola"))
        self.assertEqual(json.loads(self.pedido[0].content)["service_tier"], "priority")

    async def test_reintenta_una_vez_y_luego_lo_cuenta(self):
        ia = self.cliente(lambda n: httpx.ReadError("cerrada") if n == 1 else httpx.Response(200, json={"text": "Hola"}))
        self.assertEqual(await ia.oye(b"", 16000, []), "Hola")
        ia = self.cliente(lambda n: httpx.Response(500, text="no"))
        with self.assertRaises(PeticionRechazada):
            await ia.oye(b"", 16000, [])
        self.assertEqual(len(self.pedido), 2)

    async def test_la_voz_sale_en_muestras_enteras(self):
        async def trozos():
            for t in (b"\1", b"\2\3", b"\4\5\6"):
                yield t

        ia = self.cliente(lambda n: httpx.Response(200, content=trozos()))
        salen = [t async for t in ia.habla("Hola")]
        self.assertTrue(all(len(t) % 2 == 0 for t in salen))
        self.assertEqual(b"".join(salen), b"\1\2\3\4\5\6")


if __name__ == "__main__":
    unittest.main()
