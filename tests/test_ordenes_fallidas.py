"""An order Home Assistant could not carry out is a failure, and the model still hears about it."""

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from mcp.types import CallToolResult, TextContent  # noqa: E402

from app.mcp_bridge import CombinedMCPBridge, HomeAssistantMCPBridge, _dice_que_no  # noqa: E402
from app import mcp_bridge  # noqa: E402


def puente(resultado):
    """A combined bridge over the real client, with only the network session replaced."""

    casa = HomeAssistantMCPBridge("http://127.0.0.1:1/mcp", "x")
    clase = next(c for c in vars(mcp_bridge).values() if isinstance(c, type) and "call_tool" in vars(c)
                 and c not in (CombinedMCPBridge, HomeAssistantMCPBridge))
    casa.client = clase.__new__(clase)

    async def sesion(as_owner=False):
        async def call_tool(nombre, arguments):
            return resultado

        return SimpleNamespace(call_tool=call_tool)

    casa.client._open_session = sesion
    todos = CombinedMCPBridge([])
    todos._tool_routes = {"HassTurnOff": (casa, "HassTurnOff")}
    todos.apuntado = []
    todos.apuntes = SimpleNamespace(orden=lambda *a: todos.apuntado.append(a))
    return todos


def pide(todos):
    funciones, dicho = {}, []

    async def fuera(r):
        dicho.append(r)

    async def corre():
        await todos.register_tools_schema(None, SimpleNamespace(register_function=funciones.__setitem__))
        await funciones["HassTurnOff"](SimpleNamespace(arguments={"area": "bomba"}, result_callback=fuera))

    asyncio.run(corre())
    return dicho


def respuesta(texto, mal):
    r = CallToolResult(content=[TextContent(type="text", text=texto)])
    setattr(r, "is_error" if "is_error" in CallToolResult.model_fields else "isError", mal)
    return r


class OrdenesFallidasTests(unittest.TestCase):
    def test_a_failed_order_is_noted_and_told_to_the_model(self):
        todos = puente(respuesta("no existe", True))
        dicho = pide(todos)
        self.assertEqual(len(dicho), 1)
        self.assertIn("no existe", dicho[0])
        self.assertFalse(todos.apuntado[0][2])

    def test_a_good_order(self):
        todos = puente(respuesta('{"success": true}', False))
        self.assertEqual(pide(todos), ['{"success": true}'])
        self.assertTrue(todos.apuntado[0][2])

    def test_answers_that_say_no_without_being_errors(self):
        self.assertTrue(_dice_que_no('{"success": false, "error": "x"}'))
        self.assertTrue(_dice_que_no('{"data": {"success": [], "failed": [{"name": "x"}]}}'))
        self.assertFalse(_dice_que_no('{"data": {"success": [{"name": "x"}], "failed": []}}'))
        self.assertFalse(_dice_que_no("Son las tres"))


if __name__ == "__main__":
    unittest.main()
