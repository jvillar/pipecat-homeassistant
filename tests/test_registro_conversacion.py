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
