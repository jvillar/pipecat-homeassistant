"""Goodbyes in Spanish end the conversation; requests that contain the same words do not."""

import sys
import unittest
from pathlib import Path

ADDON_ROOT = Path(__file__).resolve().parents[1] / "addons" / "pipecat_assist"
if ADDON_ROOT.is_dir():
    sys.path.insert(0, str(ADDON_ROOT))

from app.main import _should_end_conversation  # noqa: E402


class DespedidasTests(unittest.TestCase):
    def test_despedidas(self):
        for texto in ("Nada, gracias.", "No, gracias", "Vale, ya está.", "Gracias", "Adiós.", "¡Hasta luego!", "Déjalo", "Buenas noches."):
            self.assertTrue(_should_end_conversation(texto, "De nada."), texto)

    def test_peticiones(self):
        for texto in ("¿Ya está la lavadora?", "Buenas noches, apaga todo", "Déjalo a 22", "Gracias, y apaga la cocina", "No", "Vale"):
            self.assertFalse(_should_end_conversation(texto, "Hecho."), texto)


if __name__ == "__main__":
    unittest.main()
