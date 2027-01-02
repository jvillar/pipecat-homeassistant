"""Whose voice is each piece of a phrase: what is plainly somebody else's (the television, a conversation nearby) is taken out.

A phrase is looked at in overlapping windows, as it arrives. Somebody enrolled has to be in it: with nobody known there is
nothing to compare with, and it is left as it is. Two voices at once are not separated.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

CUADRO_S = 0.1
VENTANA = 15  # frames: with less than a second the voiceprint is not reliable
PASO = 5
VOZ_MIN = 6  # frames with sound in a window to be able to say whose it is
DUENO = 0.45  # a window this alike says who is talking
AJENO = 0.35  # below it, somebody else. Measured: no window of the person is, and 95 % of the others'
MARGEN = 3  # frames kept on each side of the person's
CERCA = 10  # what cannot be told (a pause, a loose word) is kept if it is this close to the person


class Recorte:
    def __init__(self, firma: Callable[[bytes, int], dict[str, Any]], hz: int, llamada: bool):
        self._firma, self._hz, self._llamada = firma, hz, llamada
        self._cuadro = int(hz * CUADRO_S) * 2
        self._vistas: dict[tuple[int, int], dict[str, float]] = {}
        self._cola: dict[tuple[int, int], dict[str, float]] = {}  # the end of the phrase, which may yet go on
        self._uno = threading.Lock()
        self.tardado = 0.0
        self.sirve = True  # nobody is enrolled: there is no use in looking

    def mira(self, audio: bytes, final: bool = False) -> None:
        """Looks at the windows not seen yet. Slow: outside the loop."""

        with self._uno:
            n = len(audio) // self._cuadro
            self._cola = {}
            ventanas = [(i, i + VENTANA) for i in range(0, n - VENTANA + 1, PASO)]
            for v in ventanas:
                if v not in self._vistas and self.sirve:
                    self._vistas[v] = self._parecidos(audio, *v)
            if final and self.sirve and n and (not ventanas or ventanas[-1][1] < n):
                v = (max(0, n - VENTANA), n)
                self._cola[v] = self._parecidos(audio, *v)

    def _parecidos(self, audio: bytes, a: int, b: int) -> dict[str, float]:
        t = time.perf_counter()
        similitudes = self._firma(audio[a * self._cuadro : b * self._cuadro], self._hz).get("similitudes") or {}
        self.tardado += time.perf_counter() - t
        self.sirve = bool(similitudes)
        return similitudes

    def _de_quien(self, audio: bytes) -> tuple[str, list[tuple[int, int, float]]]:
        """Who is talking to it, and how much each window with voice sounds like them."""

        n = len(audio) // self._cuadro
        with self._uno:
            todas = sorted({**self._vistas, **self._cola}.items())
        if not n or not todas or not self.sirve:
            return "", []
        x = np.frombuffer(audio[: n * self._cuadro], np.int16).astype(np.float32).reshape(n, -1) / 32768
        nivel = 20 * np.log10(x.std(axis=1) + 1e-6)
        suena = nivel > max(-50.0, float(np.percentile(nivel, 95)) - 28)
        vistas = [(a, b, s) for (a, b), s in todas if b <= n and suena[a:b].sum() >= VOZ_MIN]
        if not vistas:
            return "", []
        dueno, parecido = max(((p, s[p]) for _, _, s in vistas for p in s), key=lambda q: q[1])
        # called by its name, the phrase is of whoever begins it, even if their voice is not known
        if parecido < DUENO or (self._llamada and vistas[0][2].get(dueno, 0.0) < AJENO):
            return "", []
        return dueno, [(a, b, s.get(dueno, 0.0)) for a, b, s in vistas]

    def ha_callado(self, audio: bytes) -> bool:
        """The person is over, although something else keeps sounding."""

        _, vistas = self._de_quien(audio)
        ultimas = vistas[-2:]
        return len(ultimas) == 2 and all(s < AJENO for _, _, s in ultimas) and any(s >= DUENO for _, _, s in vistas[:-2])

    def suyo(self, audio: bytes) -> tuple[str, bytes]:
        """Who is talking and the phrase without the pieces of the others."""

        dueno, vistas = self._de_quien(audio)
        if not dueno:
            return "", audio
        n = len(audio) // self._cuadro
        suma, cuantas = np.zeros(n), np.zeros(n)
        for a, b, s in vistas:
            suma[a:b] += s
            cuantas[a:b] += 1
        media = suma / np.maximum(cuantas, 1)
        propio = (cuantas > 0) & (media >= AJENO)
        queda = np.zeros(n, bool)
        for i in np.flatnonzero(propio):
            queda[max(0, i - MARGEN) : i + MARGEN + 1] = True
            cerca = slice(max(0, i - CERCA), i + CERCA + 1)
            queda[cerca] |= cuantas[cerca] == 0
        if not queda.any() or queda.all():
            return dueno, audio
        c = self._cuadro
        return dueno, b"".join(audio[i * c : (i + 1) * c] for i in np.flatnonzero(queda))
