"""Tests for the room a satellite speaks from."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import httpx

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from app.area_satelite import area_del_aparato, instrucciones_con_habitacion  # noqa: E402


def _cliente(respuesta: str, vistos: list):
    def handler(request: httpx.Request) -> httpx.Response:
        vistos.append(request)
        return httpx.Response(200, text=respuesta)

    return httpx.AsyncClient(base_url="http://core/api", transport=httpx.MockTransport(handler))


class AreaSateliteTests(unittest.IsolatedAsyncioTestCase):
    async def test_area_found(self):
        vistos: list = []
        async with _cliente("Despacho\n", vistos) as cliente:
            self.assertEqual(await area_del_aparato(cliente, "pantalla_despacho"), "Despacho")
        self.assertEqual(vistos[0].url.path, "/api/template")
        self.assertIn(b"pantalla_despacho", vistos[0].content)
        # the screen's own «default room» selector wins over the device area
        self.assertIn(b"select.pantalla_despacho_habitacion_por_defecto", vistos[0].content)

    async def test_no_area(self):
        async with _cliente("", []) as cliente:
            self.assertIsNone(await area_del_aparato(cliente, "pantalla_despacho"))

    async def test_strange_id_is_not_sent(self):
        vistos: list = []
        async with _cliente("Despacho", vistos) as cliente:
            self.assertIsNone(await area_del_aparato(cliente, "x' }}{{ states"))
        self.assertEqual(vistos, [])

    async def test_http_error_is_none(self):
        def handler(request):
            return httpx.Response(500)

        async with httpx.AsyncClient(base_url="http://core/api", transport=httpx.MockTransport(handler)) as cliente:
            self.assertIsNone(await area_del_aparato(cliente, "pantalla_despacho"))

    def test_instructions(self):
        self.assertEqual(instrucciones_con_habitacion("Hola.", None), "Hola.")
        self.assertEqual(
            instrucciones_con_habitacion("Hola.", "Despacho"),
            "Hola.\n\nHablas desde: Despacho. Si no se nombra la habitación, es esta.",
        )


if __name__ == "__main__":
    unittest.main()


class AparatoDeSesionTests(unittest.TestCase):
    def test_quita_el_flujo_del_nombre(self):
        from app.area_satelite import aparato_de_sesion

        self.assertEqual(aparato_de_sesion("openai-realtime:pantalla_despacho"), "pantalla_despacho")
        self.assertEqual(aparato_de_sesion("pantalla_despacho"), "pantalla_despacho")
        self.assertEqual(aparato_de_sesion("openai-realtime:192.168.18.34"), "192.168.18.34")
