"""Each frame of the made-up audio says in its level whose voice it is."""

import unittest

import numpy as np

from addons.pipecat_assist.app.recorte import Recorte


def trozo(quien, segundos):
    return (np.tile([1, -1], int(8000 * segundos)) * quien).astype(np.int16).tobytes()


ANA, OTRO, NADA = 8000, 6000, 0


def firma(audio, hz):
    x = np.abs(np.frombuffer(audio, np.int16))
    return {"similitudes": {"Ana": 0.7 * float((x == ANA).sum()) / max(1, int((x > 0).sum()))}}


class RecorteTests(unittest.TestCase):
    def mira(self, *trozos, llamada=True, firma=firma):
        audio = b"".join(trozos)
        r = Recorte(firma, 16000, llamada)
        r.mira(audio, final=True)
        return r, audio

    def queda(self, *trozos, **mas):
        r, audio = self.mira(*trozos, **mas)
        dueno, suyo = r.suyo(audio)
        x = np.abs(np.frombuffer(suyo, np.int16))
        return dueno, (x == ANA).sum() / 16000, (x == OTRO).sum() / 16000

    def test_quita_a_los_demas_y_nada_de_ella(self):
        for trozos in (
            (trozo(ANA, 3), trozo(OTRO, 4)),
            (trozo(ANA, 3), trozo(OTRO, 4), trozo(ANA, 2)),
        ):
            dueno, suya, ajena = self.queda(*trozos)
            self.assertEqual(dueno, "Ana")
            self.assertGreaterEqual(suya, len(trozos) == 3 and 5 or 3)
            self.assertLess(ajena, 2.2)

    def test_lo_que_no_se_puede_juzgar_se_queda(self):
        self.assertEqual(self.queda(trozo(ANA, 2), trozo(NADA, 0.8), trozo(ANA, 0.3))[1], 2.3)
        self.assertEqual(self.queda(trozo(ANA, 0.4))[1], 0.4)

    def test_sin_nadie_conocido_no_se_toca(self):
        for f in (lambda a, hz: {"similitudes": {}}, lambda a, hz: {"similitudes": {"Ana": 0.4}}):
            self.assertEqual(self.queda(trozo(ANA, 3), trozo(OTRO, 3), firma=f), ("", 3, 3))

    def test_la_frase_es_de_quien_la_llama(self):
        self.assertEqual(self.queda(trozo(OTRO, 3), trozo(ANA, 3)), ("", 3, 3))
        self.assertEqual(self.queda(trozo(OTRO, 3), trozo(ANA, 3), llamada=False)[0], "Ana")

    def test_ha_callado_aunque_otros_sigan(self):
        for trozos, callado in (
            ((trozo(ANA, 3),), False), ((trozo(ANA, 3), trozo(OTRO, 0.8)), False), ((trozo(ANA, 3), trozo(OTRO, 2)), True),
            ((trozo(OTRO, 5),), False), ((trozo(ANA, 3), trozo(OTRO, 2), trozo(ANA, 1)), False),
        ):
            r, audio = self.mira(*trozos)
            self.assertEqual(r.ha_callado(audio), callado)
