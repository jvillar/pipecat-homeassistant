import sys
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

import asyncio
import unittest
from types import SimpleNamespace

from app.registro_conversacion import registrar_conversacion


class _Agregador:
    def __init__(self):
        self.manejadores = {}

    def event_handler(self, nombre):
        def poner(funcion):
            self.manejadores[nombre] = funcion
            return funcion

        return poner


class RegistroConversacionTests(unittest.TestCase):
    def test_apunta_lo_que_se_oye_y_lo_que_contesta(self):
        usuario, asistente, lineas = _Agregador(), _Agregador(), []
        registrar_conversacion(usuario, asistente, "pantalla_despacho", lineas.append)
        asyncio.run(usuario.manejadores["on_user_turn_message_added"](usuario, SimpleNamespace(content="¿Cómo está el despacho?")))
        asyncio.run(asistente.manejadores["on_assistant_turn_stopped"](asistente, SimpleNamespace(content="Luces apagadas.", interrupted=True)))
        asyncio.run(asistente.manejadores["on_assistant_turn_stopped"](asistente, SimpleNamespace(content="", interrupted=False)))
        self.assertEqual(
            lineas,
            [
                "Conversation pantalla_despacho user: ¿Cómo está el despacho?",
                "Conversation pantalla_despacho assistant (interrupted): Luces apagadas.",
            ],
        )


class RegistroConOidoTests(unittest.TestCase):
    def test_guarda_lo_oido_para_las_herramientas(self):
        from app.oido import OidoDeSesion

        async def caso():
            usuario, asistente, oido = _Agregador(), _Agregador(), OidoDeSesion()
            registrar_conversacion(usuario, asistente, "pantalla_despacho", lambda _l: None, oido=oido)
            await usuario.manejadores["on_user_turn_started"](usuario, None)
            await usuario.manejadores["on_user_turn_message_added"](usuario, SimpleNamespace(content="Fui al despacho."))
            return await oido.ultimo(espera=0.1)

        self.assertEqual(asyncio.run(caso()), "Fui al despacho.")
