"""The panel's API: the state of each satellite and the story of each request."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.cuaderno import Apuntes, Cuaderno  # noqa: E402
from app.panel import contar_orden, rutas  # noqa: E402


class PanelTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.t = 1_790_000_000.0
        self.cuaderno = Cuaderno(Path(self._tmp.name), reloj=lambda: self.t)
        self.aparatos = [{"id": "sala", "fase": "idle", "area": "Taller", "habitacion": "Sala", "wifi": -60, "volumen": 50}]

        async def de_ha():
            if self.aparatos is None:
                raise OSError("Core caído")
            return self.aparatos

        app = FastAPI()
        app.include_router(rutas(self.cuaderno, de_ha))
        self.web = TestClient(app)
        self.a = Apuntes(self.cuaderno, "sala")

    def pide(self, texto, contesta=None, orden=None):
        self.a.despierta()
        self.a.empieza()
        self.t += 2
        self.a.termina()
        self.a.quien({"persona": "Ana", "seguridad": "segura", "similitudes": {"Ana": 0.81}}, b"\1\0" * 1600)
        self.a.oye(texto)
        if orden:
            self.a.orden(*orden)
        if contesta:
            self.t += 1.5
            self.a.habla()
            self.a.dice(contesta, False)

    def turnos(self, **q):
        return self.web.get("/api/panel/turnos", params=q).json()["turnos"]

    def test_the_story_of_a_good_request(self):
        self.pide("Apaga la sala", "Hecho.", ("HassTurnOff", {"area": "Sala"}, True, "{}", 0.2))
        (f,) = self.turnos()
        self.assertEqual((f["aparato"], f["quien"], f["resultado"], f["tardo"]), ("Sala", "Ana (81 %)", "bien", 1.5))
        t = self.web.get(f"/api/panel/turnos/{f['id']}").json()
        self.assertEqual([p["texto"] for p in t["pasos"]],
                         ["Oye «Alexa».", "Terminas de hablar.", "Apaga: Sala.", "Empieza a contestar."])
        self.assertEqual(t["pasos"][-1]["t"], 1.5)
        self.assertEqual(t["por_que"], "Fue bien.")

    def test_a_lost_request_is_explained_and_shown_in_now(self):
        self.pide("Apaga las luces")
        self.a.nota("session_ended")
        self.t += 60
        (f,) = self.turnos(filtro="mal")
        self.assertIn("se perdió", self.web.get(f"/api/panel/turnos/{f['id']}").json()["por_que"])
        self.assertEqual([m["id"] for m in self.web.get("/api/panel/ahora").json()["mirar"]], [f["id"]])

    def test_a_lost_request_repeated_and_answered_went_well(self):
        self.pide("Apaga las luces")
        self.a.nota("session_ended")
        self.a.nota("turn_repeated")
        self.a.habla()
        self.a.dice("Hecho.", False)
        (f,) = self.turnos(filtro="bien")
        self.assertIn("se repitió", self.web.get(f"/api/panel/turnos/{f['id']}").json()["por_que"])

    def test_filters_search_and_marks(self):
        self.pide("Apaga la sala", "Hecho.")
        self.pide("Qué hora es", "Las tres.")
        self.assertEqual([f["texto"] for f in self.turnos(busca="HORA")], ["Qué hora es"])
        id_ = self.turnos()[0]["id"]
        self.assertEqual(self.turnos(filtro="mal"), [])
        self.web.post(f"/api/panel/turnos/{id_}/marca", json={"mal": True})
        self.assertEqual([f["id"] for f in self.turnos(filtro="mal")], [id_])
        self.assertEqual(self.web.get("/api/panel/turnos", params={"filtro": "x"}).status_code, 400)

    def test_pages(self):
        for i in range(45):
            self.pide(f"p{i}", "ok")
        primera = self.web.get("/api/panel/turnos").json()
        self.assertEqual((len(primera["turnos"]), primera["hay_mas"]), (40, True))
        segunda = self.web.get("/api/panel/turnos", params={"antes": primera["turnos"][-1]["id"]}).json()
        self.assertEqual(([t["texto"] for t in segunda["turnos"]], segunda["hay_mas"]), (["p4", "p3", "p2", "p1", "p0"], False))

    def test_audio_and_delete(self):
        self.pide("Hola", "Hola.")
        id_ = self.turnos()[0]["id"]
        self.assertEqual(self.web.get(f"/api/panel/turnos/{id_}/audio").headers["content-type"], "audio/wav")
        self.assertEqual(self.web.delete(f"/api/panel/turnos/{id_}").status_code, 200)
        self.assertEqual(self.web.get(f"/api/panel/turnos/{id_}/audio").status_code, 404)
        self.assertEqual(self.web.get(f"/api/panel/turnos/{id_}").status_code, 404)

    def test_now_weak_wifi_and_disconnected(self):
        self.aparatos[0]["wifi"] = -80
        self.assertEqual([m["tipo"] for m in self.web.get("/api/panel/ahora").json()["mirar"]], ["wifi"])

    def test_disconnected_since(self):
        self.a.abre()
        self.a.cierra()
        d = self.web.get("/api/panel/ahora").json()
        self.assertEqual((d["aparatos"][0]["fase"], d["aparatos"][0]["desde"]), ("sin_conexion", self.t))

    def test_with_home_assistant_down_it_still_answers(self):
        self.aparatos = None
        self.assertFalse(self.web.get("/api/panel/ahora").json()["ha"])

    def test_the_page_and_nothing_else(self):
        self.assertEqual(self.web.get("/panel/").status_code, 200)
        self.assertEqual(self.web.get("/panel/panel.js").status_code, 200)
        self.assertEqual(self.web.get("/panel/..%2Fmain.py").status_code, 404)

    def test_orders_in_words(self):
        self.assertEqual(contar_orden("HassTurnOn", {"name": "Lámpara"}), "Enciende: Lámpara")
        self.assertEqual(contar_orden("voz_clima_habitacion", {"habitacion": "sala", "accion": "enfriar", "temperatura": 23}),
                         "Clima habitacion: sala, enfriar, 23")

    def test_a_request_nobody_called_for_says_so(self):
        self.pide("Hola", contesta="Hola.")
        self.t += 60
        self.a.empieza()
        self.a.termina()
        self.a.oye("ponme otra cerveza")
        suelta, llamada = self.web.get("/api/panel/turnos").json()["turnos"]
        self.assertEqual((suelta["llamada"], llamada["llamada"]), (False, True))
        detalle = self.web.get(f"/api/panel/turnos/{suelta['id']}").json()
        self.assertIn("seguía escuchando", detalle["pasos"][0]["texto"])

    def test_what_woke_it_can_be_played(self):
        self.pide("Hola", contesta="Hola.")
        (t,) = self.web.get("/api/panel/turnos").json()["turnos"]
        url = f"/api/panel/turnos/{t['id']}"
        self.assertFalse(self.web.get(url).json()["previo"])
        self.assertEqual(self.web.get(url + "/previo").status_code, 404)
        self.a.previo(b"\1\0" * 100)
        self.a.previo(b"")
        self.assertTrue(self.web.get(url).json()["previo"])
        self.assertEqual(self.web.get(url + "/previo").headers["content-type"], "audio/wav")


if __name__ == "__main__":
    unittest.main()
