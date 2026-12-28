"""The notebook of requests: what each satellite was asked and what came of it."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from app.cuaderno import Apuntes, Cuaderno, resultado  # noqa: E402


class CuadernoTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.t = 1000.0
        self.cuaderno = Cuaderno(Path(self._tmp.name), reloj=lambda: self.t)
        self.a = Apuntes(self.cuaderno, "sala")

    def pide(self, texto):
        self.a.despierta()
        self.a.empieza()
        self.t += 2
        self.a.termina()
        self.a.quien({"persona": "Ana", "seguridad": "segura"}, b"\1\0" * 1600)
        self.a.oye(texto)

    def contesta(self, texto, cortada=False):
        self.t += 1
        self.a.habla()
        self.a.dice(texto, cortada)

    def todos(self):
        return self.cuaderno.listar()

    def res(self, t):
        return resultado(t, self.t)

    def test_an_answered_request_is_one_row_with_its_steps(self):
        self.pide("Apaga la sala")
        self.a.orden("HassTurnOff", {"area": "Sala"}, True, "{}", 0.3)
        self.contesta("Sala apagada.")
        (t,) = self.todos()
        self.assertEqual((t.texto, t.persona, t.respuesta), ("Apaga la sala", "Ana", "Sala apagada."))
        self.assertEqual([p["tipo"] for p in t.pasos], ["orden"])
        self.assertEqual(t.primera_voz - t.fin, 1)
        self.assertTrue(t.audio and self.cuaderno.ruta_audio(t.id).exists())
        self.assertEqual(self.res(t), "bien")

    def test_a_request_nobody_answers_says_so_with_what_happened(self):
        self.pide("Apaga las luces")
        self.a.nota("session_ended")
        self.assertEqual(self.res(self.todos()[0]), "en_curso")
        self.t += 30
        self.assertEqual(self.res(self.todos()[0]), "sin_respuesta")
        self.assertEqual(self.todos()[0].pasos[0]["que"], "session_ended")

    def test_a_call_with_no_words_is_a_false_wake(self):
        self.a.despierta()
        self.a.empieza()
        self.a.termina()
        self.t += 30
        self.assertEqual(self.res(self.todos()[0]), "nadie")

    def test_a_noise_after_a_reply_leaves_no_row(self):
        self.pide("Hola")
        self.contesta("Hola.")
        self.a.empieza()
        self.a.termina()
        self.a.cierra()
        self.assertEqual([t.texto for t in self.todos()], ["Hola"])

    def test_a_pause_in_the_middle_is_the_same_request(self):
        self.pide("Apaga la sala")
        self.t += 1
        self.a.empieza()
        self.t += 1
        self.a.termina()
        self.a.oye("y la cocina")
        self.assertEqual([t.texto for t in self.todos()], ["Apaga la sala y la cocina"])

    def test_a_reply_cut_by_a_new_call_stays_with_its_request(self):
        self.pide("Cuenta un cuento")
        self.t += 1
        self.a.habla()
        self.a.despierta()
        self.a.dice("Había una vez", True)
        nuevo, viejo = self.todos()
        self.assertEqual((viejo.respuesta, viejo.cortada, nuevo.respuesta), ("Había una vez", True, ""))
        self.assertEqual(self.res(viejo), "cortada")

    def test_a_reply_without_voice_goes_to_the_latest_request(self):
        self.pide("Hola")
        self.contesta("Hola.")
        self.pide("Adiós")
        self.a.dice("Adiós.", False)
        self.assertEqual([t.respuesta for t in self.todos()], ["Adiós.", "Hola."])

    def test_calling_again_before_the_answer_is_noted(self):
        self.pide("Apaga la sala")
        self.t += 3
        self.a.despierta()
        self.assertEqual(self.todos()[1].pasos[0]["que"], "rellamada")

    def test_a_failed_order_is_a_failure_even_if_it_apologises(self):
        self.pide("Apaga la sala")
        self.a.orden("HassTurnOff", {}, False, "error", 0.1)
        self.contesta("No he podido.")
        self.assertEqual(self.res(self.todos()[0]), "fallo")

    def test_the_mark_survives_later_writes(self):
        self.pide("Apaga la sala")
        self.cuaderno.marcar(self.todos()[0].id, True)
        self.contesta("Hecho.")
        self.assertTrue(self.todos()[0].marcada)

    def test_audio_goes_first_and_then_the_text(self):
        import os

        self.pide("Hola")
        self.contesta("Hola.")
        id_ = self.todos()[0].id
        os.utime(self.cuaderno.ruta_audio(id_), (self.t, self.t))
        self.t += 8 * 86400
        self.cuaderno.limpiar()
        self.assertFalse(self.cuaderno.ruta_audio(id_).exists())
        self.assertFalse(self.todos()[0].audio)
        self.t += 90 * 86400
        self.cuaderno.limpiar()
        self.assertEqual(self.todos(), [])

    def test_deleting_takes_the_audio_too(self):
        self.pide("Hola")
        id_ = self.todos()[0].id
        self.assertTrue(self.cuaderno.borrar(id_))
        self.assertFalse(self.cuaderno.ruta_audio(id_).exists())
        self.assertEqual(self.todos(), [])

    def test_a_broken_notebook_does_not_break_the_conversation(self):
        self.cuaderno._db.close()
        self.pide("Hola")
        self.contesta("Hola.")

    def test_what_woke_it_is_kept_with_its_call(self):
        self.a.despierta()
        self.a.previo(b"\1\0" * 800)
        self.a.previo(b"\2\0" * 800)
        self.a.previo(b"")
        ruta = self.cuaderno.ruta_previo(self.todos()[0].id)
        self.assertEqual(ruta.stat().st_size, 44 + 3200)
        self.cuaderno.borrar(self.todos()[0].id)
        self.assertFalse(ruta.exists())

    def test_what_woke_it_expires_like_any_audio(self):
        import os

        self.a.despierta()
        self.a.previo(b"\1\0")
        self.a.previo(b"")
        ruta = self.cuaderno.ruta_previo(self.todos()[0].id)
        os.utime(ruta, (self.t, self.t))
        self.t += 8 * 86400
        self.cuaderno.limpiar()
        self.assertFalse(ruta.exists())

    def test_connections(self):
        self.a.abre()
        self.t += 5
        self.a.cierra()
        self.assertEqual(self.cuaderno.ultima_conexion("sala"), (1005.0, False))


if __name__ == "__main__":
    unittest.main()
