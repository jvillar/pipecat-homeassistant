import asyncio
import sys
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema

from app.mcp_bridge import CombinedMCPBridge
from app.oido import OidoDeSesion


class OidoDeSesionTests(unittest.TestCase):
    def test_da_lo_oido_en_este_turno(self):
        async def caso():
            oido = OidoDeSesion()
            oido.turno_empieza()
            oido.oido("Enfría el despacho.")
            return await oido.ultimo(espera=0.1)

        self.assertEqual(asyncio.run(caso()), "Enfría el despacho.")

    def test_espera_a_lo_oido_si_llega_despues_de_la_orden(self):
        async def caso():
            oido = OidoDeSesion()
            oido.turno_empieza()
            asyncio.get_running_loop().call_later(0.05, oido.oido, "Fui al despacho.")
            return await oido.ultimo(espera=1.0)

        self.assertEqual(asyncio.run(caso()), "Fui al despacho.")

    def test_no_reutiliza_lo_oido_en_el_turno_anterior(self):
        async def caso():
            oido = OidoDeSesion()
            oido.turno_empieza()
            oido.oido("Enciende la luz.")
            oido.turno_empieza()
            return await oido.ultimo(espera=0.05)

        self.assertEqual(asyncio.run(caso()), "")


class _Puente:
    name = "Home Assistant MCP"

    def __init__(self):
        self.llamadas = []

    async def tools_schema(self, **_):
        return ToolsSchema(
            standard_tools=[
                FunctionSchema(
                    name="script__voz_luces_habitacion",
                    description="Luces",
                    properties={"habitacion": {"type": "string"}, "oido": {"type": "string"}},
                    required=["habitacion"],
                ),
                FunctionSchema(name="script__voz_consultar", description="Consulta", properties={"que": {"type": "string"}}, required=["que"]),
            ]
        )

    async def call_tool(self, name, arguments):
        self.llamadas.append((name, arguments))
        return "{}"


class PuenteConOidoTests(unittest.TestCase):
    def _combinado(self):
        puente = _Puente()
        combinado = CombinedMCPBridge([])
        combinado.bridges = [({"id": "ha", "prefer_unprefixed": True}, puente)]
        return combinado, puente

    def test_el_modelo_no_ve_el_campo_oido(self):
        combinado, _ = self._combinado()
        herramientas = asyncio.run(combinado.tools_schema())
        luces = next(t for t in herramientas.standard_tools if t.name == "script__voz_luces_habitacion")
        self.assertNotIn("oido", luces.properties)

    def test_las_herramientas_con_oido_reciben_lo_que_oyo_el_reconocedor(self):
        async def caso():
            combinado, puente = self._combinado()
            combinado.oido = OidoDeSesion()
            await combinado.tools_schema()
            combinado.oido.turno_empieza()
            combinado.oido.oido("Fui al despacho.")
            await combinado.call_tool("script__voz_luces_habitacion", {"habitacion": "Despacho", "oido": "apaga"})
            await combinado.call_tool("script__voz_consultar", {"que": "coche"})
            return puente.llamadas

        self.assertEqual(
            asyncio.run(caso()),
            [
                ("script__voz_luces_habitacion", {"habitacion": "Despacho", "oido": "Fui al despacho."}),
                ("script__voz_consultar", {"que": "coche"}),
            ],
        )


class PuenteConHablanteTests(unittest.TestCase):
    def test_las_herramientas_con_hablante_reciben_quien_habla_y_el_modelo_no_lo_ve(self):
        from app.huella import HablanteDeSesion

        class _PuenteHablante(_Puente):
            async def tools_schema(self, **_):
                return ToolsSchema(
                    standard_tools=[
                        FunctionSchema(
                            name="script__voz_consultar",
                            description="Consulta",
                            properties={"que": {"type": "string"}, "hablante": {"type": "string"}},
                            required=["que"],
                        )
                    ]
                )

        async def caso():
            puente = _PuenteHablante()
            combinado = CombinedMCPBridge([])
            combinado.bridges = [({"id": "ha", "prefer_unprefixed": True}, puente)]
            herramientas = await combinado.tools_schema()
            visible = herramientas.standard_tools[0].properties
            combinado.hablante = HablanteDeSesion()
            combinado.hablante.turno_empieza()
            combinado.hablante.listo({"persona": "Fabiola", "seguridad": "segura"})
            await combinado.call_tool("script__voz_consultar", {"que": "movil", "hablante": "José"})
            return visible, puente.llamadas

        visible, llamadas = asyncio.run(caso())
        self.assertNotIn("hablante", visible)
        self.assertEqual(
            llamadas,
            [("script__voz_consultar", {"que": "movil", "hablante": '{"persona": "Fabiola", "seguridad": "segura"}'})],
        )
