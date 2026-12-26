"""Only Home Assistant reaches the add-on's port, except the satellites, which bring their own token."""

import asyncio
import sys
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from app.puerta import Puerta, Usuarios  # noqa: E402

GENTE = [
    {"id": "ana", "name": "Ana", "group_ids": ["system-admin"], "is_active": True},
    {"id": "luis", "name": "Luis", "group_ids": ["system-users"], "is_active": True},
    {"id": "eva", "name": "Eva", "group_ids": ["system-users"], "is_active": True},
    {"id": "baja", "name": "Baja", "group_ids": ["system-admin"], "is_active": False},
]


def pide(camino, origen, uid=None, tipo="http", servidor="192.168.1.2", leer=None):
    async def lista():
        return GENTE

    async def app(scope, receive, send):
        await send({"type": "dentro"})

    enviado = []

    async def send(m):
        enviado.append(m)

    async def receive():
        return {"type": "websocket.connect"}

    puerta = Puerta(app, usuarios=Usuarios(leer or lista), invitados=lambda: ["Luis"])
    cabeceras = [(b"x-remote-user-id", uid.encode())] if uid else []
    asyncio.run(puerta({"type": tipo, "path": camino, "client": (origen, 1), "server": (servidor, 7860),
                        "headers": cabeceras}, receive, send))
    return enviado[0]["type"] == "dentro"


class PuertaTests(unittest.TestCase):
    def test_the_house_network_gets_nothing(self):
        for camino in ("/", "/api/assist/config", "/api/assist/mcp/history", "/api/panel/turnos", "/panel/", "/start"):
            self.assertFalse(pide(camino, "192.168.1.50"), camino)
            self.assertFalse(pide(camino, "100.64.0.9"), camino)

    def test_a_header_from_the_network_does_not_help(self):
        self.assertFalse(pide("/api/assist/config", "192.168.1.50", uid="ana"))

    def test_websockets_are_covered_too(self):
        self.assertFalse(pide("/api/assist/stt/stream", "192.168.1.50", tipo="websocket"))

    def test_satellites_and_offers_keep_their_own_token_check(self):
        self.assertTrue(pide("/api/assist/esphome", "192.168.1.34", tipo="websocket"))
        self.assertTrue(pide("/api/offer", "192.168.1.34"))
        self.assertTrue(pide("/sessions/x/api/offer", "192.168.1.34"))

    def test_core_on_this_machine_gets_in(self):
        for origen in ("127.0.0.1", "172.30.32.1", "::ffff:127.0.0.1"):
            self.assertTrue(pide("/api/assist/conversation", origen), origen)
        self.assertTrue(pide("/api/assist/conversation", "192.168.1.2"))

    def test_an_administrator_reaches_everything(self):
        self.assertTrue(pide("/api/assist/config", "172.30.32.2", uid="ana"))
        self.assertTrue(pide("/api/panel/turnos", "172.30.32.2", uid="ana"))

    def test_a_listed_person_reaches_only_the_panel(self):
        self.assertTrue(pide("/panel/", "172.30.32.2", uid="luis"))
        self.assertTrue(pide("/api/panel/turnos", "172.30.32.2", uid="luis"))
        for camino in ("/", "/api/assist/config", "/api/huellas", "/panelx"):
            self.assertFalse(pide(camino, "172.30.32.2", uid="luis"), camino)

    def test_nobody_else_reaches_the_panel(self):
        for uid in ("eva", "baja", "otro", None):
            self.assertFalse(pide("/api/panel/turnos", "172.30.32.2", uid=uid), uid)

    def test_with_core_down_and_nobody_known_it_stays_closed(self):
        async def caido():
            raise OSError("no")

        self.assertFalse(pide("/api/panel/turnos", "172.30.32.2", uid="ana", leer=caido))


if __name__ == "__main__":
    unittest.main()
