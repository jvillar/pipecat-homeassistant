"""Who is speaking: each user turn's voiceprint against the people enrolled in this house.

The microphone audio a satellite sends (already echo-cancelled on the device) is kept in a short ring. When a user turn
stops, the turn is cut from the ring, its voiceprint is computed (sherpa-onnx speaker embedding) and compared with the
enrolled people. Tools that declare a hidden `hablante` field get the result, like `oido`.

Everything lives under DATA_DIR/huellas: `personas.json` (one averaged, normalized voiceprint per person),
`ajustes.json` (thresholds, how many days to keep turn recordings) and, only when asked for, `turnos/` (each turn as a
WAV with its transcript, to measure how well voices separate).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from loguru import logger

from pipecat.frames.frames import Frame, InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

MODELO = Path(os.environ.get("VOICEPRINT_MODEL", "/opt/huellas/campplus-zh-en.onnx"))
AJUSTES_POR_DEFECTO = {"umbral_seguro": 0.50, "umbral_dudoso": 0.40, "guardar_dias": 0}
# the server's voice detection reports the start late (its own padding plus the network): take a little earlier
ADELANTO_INICIO_S = 0.8
DESCONOCIDA = {"persona": "", "seguridad": "desconocida"}


class AnilloDeAudio:
    """The last seconds of a satellite's microphone, with the monotonic time each chunk arrived."""

    def __init__(self, segundos: float = 30.0):
        self._segundos = segundos
        self._trozos: deque[tuple[float, bytes, int]] = deque()

    def guardar(self, audio: bytes, sample_rate: int, cuando: float | None = None) -> None:
        cuando = time.monotonic() if cuando is None else cuando
        self._trozos.append((cuando, audio, sample_rate))
        while self._trozos and cuando - self._trozos[0][0] > self._segundos:
            self._trozos.popleft()

    def recorte(self, desde: float, hasta: float) -> tuple[bytes, int]:
        partes = [(a, sr) for t, a, sr in self._trozos if desde <= t <= hasta]
        if not partes:
            return b"", 16000
        return b"".join(a for a, _ in partes), partes[-1][1]


class GrabadorDeAnillo(FrameProcessor):
    """Copies the microphone frames into the ring on their way through the pipeline."""

    def __init__(self, anillo: AnilloDeAudio):
        super().__init__()
        self.anillo = anillo

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame) and frame.num_channels == 1:
            self.anillo.guardar(frame.audio, frame.sample_rate)
        await self.push_frame(frame, direction)


def _extractor_sherpa(modelo: Path) -> Callable[[np.ndarray, int], np.ndarray]:
    import sherpa_onnx  # imported here: tests and houses without the model never load it

    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(modelo), num_threads=2)
    )

    def extraer(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate, audio)
        stream.input_finished()
        return np.array(extractor.compute(stream), dtype=np.float32)

    return extraer


def _normal(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Huellas:
    def __init__(self, carpeta: Path, extractor: Callable[[np.ndarray, int], np.ndarray] | None = None):
        self.carpeta = Path(carpeta)
        self._extractor = extractor
        self._altas: dict[str, list[Any]] = {}

    # stored state ------------------------------------------------------------------------------------------------

    def _leer(self, nombre: str, defecto: dict) -> dict:
        try:
            return {**defecto, **json.loads((self.carpeta / nombre).read_text())}
        except (FileNotFoundError, ValueError):
            return dict(defecto)

    def _escribir(self, nombre: str, datos: dict) -> None:
        self.carpeta.mkdir(parents=True, exist_ok=True)
        tmp = self.carpeta / f".{nombre}.tmp"
        tmp.write_text(json.dumps(datos, ensure_ascii=False))
        tmp.replace(self.carpeta / nombre)

    def ajustes(self) -> dict:
        return self._leer("ajustes.json", AJUSTES_POR_DEFECTO)

    def ajustar(self, **cambios: Any) -> dict:
        datos = self.ajustes()
        datos.update({k: v for k, v in cambios.items() if k in AJUSTES_POR_DEFECTO and v is not None})
        self._escribir("ajustes.json", datos)
        return datos

    def _personas(self) -> dict:
        # voiceprints of two models cannot be compared, even if they are the same size
        return {n: p for n, p in self._leer("personas.json", {}).items() if p.get("modelo") == MODELO.stem}

    def personas(self) -> dict[str, int]:
        return {nombre: int(p["frases"]) for nombre, p in self._personas().items()}

    def aprender(self, persona: str, huella: np.ndarray) -> None:
        datos = self._personas()
        actual = datos.get(persona)
        nueva = _normal(huella)
        if actual:
            n = int(actual["frases"])
            suma = np.asarray(actual["huella"], dtype=np.float32) * n + nueva
            datos[persona] = {"huella": (suma / (n + 1)).tolist(), "frases": n + 1, "modelo": MODELO.stem}
        else:
            datos[persona] = {"huella": nueva.tolist(), "frases": 1, "modelo": MODELO.stem}
        self._escribir("personas.json", datos)

    def olvidar(self, persona: str) -> None:
        datos = self._personas()
        datos.pop(persona, None)
        self._escribir("personas.json", datos)

    # enrolment: the next turns of one satellite belong to one person ------------------------------------------------

    def aprender_siguientes(self, aparato: str, persona: str, frases: int) -> None:
        self._altas[aparato] = [persona, max(1, int(frases))]

    def alta_pendiente(self, aparato: str) -> str | None:
        alta = self._altas.get(aparato)
        return alta[0] if alta else None

    def alta_hecha(self, aparato: str) -> None:
        alta = self._altas.get(aparato)
        if not alta:
            return
        alta[1] -= 1
        if alta[1] <= 0:
            del self._altas[aparato]

    def altas(self) -> dict[str, dict]:
        return {a: {"persona": p, "quedan": n} for a, (p, n) in self._altas.items()}

    # identification ------------------------------------------------------------------------------------------------

    def huella(self, audio: bytes, sample_rate: int) -> np.ndarray:
        if self._extractor is None:
            self._extractor = _extractor_sherpa(MODELO)
        muestras = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        return _normal(self._extractor(muestras, sample_rate))

    def comprobar(self) -> dict:
        """Compute the voiceprint of one second of noise: proves the model loads and runs in this process."""

        ruido = (np.random.default_rng(0).normal(0, 3000, 16000)).astype(np.int16).tobytes()
        t = time.perf_counter()
        h = self.huella(ruido, 16000)
        return {"dimension": int(h.shape[0]), "milisegundos": round((time.perf_counter() - t) * 1000)}

    def identificar(self, huella: np.ndarray) -> dict:
        h = _normal(huella)
        ajustes = self.ajustes()
        similitudes = {
            nombre: round(float(np.dot(h, _normal(np.asarray(p["huella"])))), 3)
            for nombre, p in self._personas().items()
        }
        if not similitudes:
            return {**DESCONOCIDA, "similitudes": {}}
        mejor = max(similitudes, key=similitudes.get)
        s = similitudes[mejor]
        if s >= ajustes["umbral_seguro"]:
            return {"persona": mejor, "seguridad": "segura", "similitudes": similitudes}
        if s >= ajustes["umbral_dudoso"]:
            return {"persona": mejor, "seguridad": "dudosa", "similitudes": similitudes}
        return {**DESCONOCIDA, "similitudes": similitudes}

    # recordings for measuring ----------------------------------------------------------------------------------------

    def guardar_turno(self, audio: bytes, sample_rate: int, datos: dict) -> Path | None:
        if int(self.ajustes()["guardar_dias"]) <= 0 or not audio:
            return None
        carpeta = self.carpeta / "turnos"
        carpeta.mkdir(parents=True, exist_ok=True)
        nombre = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        wav = carpeta / f"{nombre}.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(audio)
        wav.with_suffix(".json").write_text(json.dumps(datos, ensure_ascii=False))
        return wav

    def limpiar_turnos(self) -> None:
        dias = int(self.ajustes()["guardar_dias"])
        carpeta = self.carpeta / "turnos"
        if not carpeta.is_dir():
            return
        limite = time.time() - max(dias, 0) * 86400
        for f in carpeta.iterdir():
            if dias <= 0 or f.stat().st_mtime < limite:
                f.unlink(missing_ok=True)


class HablanteDeSesion:
    """Who spoke in the current turn, for the tools that ask; they wait a little if the voiceprint is still running."""

    def __init__(self) -> None:
        self._resultado: dict = dict(DESCONOCIDA)
        self._listo = asyncio.Event()
        self._listo.set()

    def turno_empieza(self) -> None:
        self._resultado = dict(DESCONOCIDA)
        self._listo = asyncio.Event()

    def listo(self, resultado: dict) -> None:
        self._resultado = resultado
        self._listo.set()

    async def ultimo(self, espera: float = 2.0) -> str:
        try:
            await asyncio.wait_for(self._listo.wait(), espera)
        except asyncio.TimeoutError:
            return json.dumps(DESCONOCIDA)
        return json.dumps(
            {"persona": self._resultado.get("persona", ""), "seguridad": self._resultado.get("seguridad", "desconocida")},
            ensure_ascii=False,
        )


# Clicks and knocks score 0-0.34 against the people enrolled, who themselves score above 0.5.
NADIE_CONOCIDO = 0.4


def seguir_hablantes(
    usuario: Any,
    anillo: AnilloDeAudio,
    huellas: Huellas,
    hablante: HablanteDeSesion,
    aparato: str,
    escribir: Callable[[str], None] = logger.info,
    apuntes: Any = None,
    nadie: Callable[[], None] | None = None,
) -> None:
    """Identify the speaker of every user turn of one session (and enrol, and record, when asked).

    `apuntes` (the panel's notebook) also gets who spoke and the turn's audio. `nadie` is called when the voice looks
    like nobody enrolled: a visitor, or a noise."""

    estado: dict[str, Any] = {"inicio": 0.0, "grabado": None}

    @usuario.event_handler("on_user_turn_started")
    async def _empieza(_agregador, _estrategia):
        # the previous turn's recording stays: its transcript can arrive after this turn started
        estado["inicio"] = time.monotonic() - ADELANTO_INICIO_S
        hablante.turno_empieza()

    @usuario.event_handler("on_user_turn_stopped")
    async def _termina(_agregador, _estrategia, _mensaje=None):
        audio, sr = anillo.recorte(estado["inicio"], time.monotonic())
        estado["grabado"] = None
        if len(audio) < sr * 2 * 0.3:  # under 0.3 s there is nothing to recognise
            hablante.listo(dict(DESCONOCIDA))
            return
        try:
            huella = await asyncio.to_thread(huellas.huella, audio, sr)
        except Exception as err:  # a missing model must not break the conversation
            logger.warning("Voiceprint failed: {}", err)
            hablante.listo(dict(DESCONOCIDA))
            if apuntes is not None:
                apuntes.quien(DESCONOCIDA, audio, sr)
            return
        alta = huellas.alta_pendiente(aparato)
        if alta:
            huellas.aprender(alta, huella)
            huellas.alta_hecha(aparato)
            escribir(f"Speaker {aparato}: enrolled a turn for {alta}")
        resultado = huellas.identificar(huella)
        hablante.listo(resultado)
        if nadie is not None and max(resultado.get("similitudes", {}).values(), default=0.0) < NADIE_CONOCIDO:
            nadie()
        if apuntes is not None:
            apuntes.quien(resultado, audio, sr)
        escribir(
            f"Speaker {aparato}: {resultado['persona'] or '?'} {resultado['seguridad']} {resultado.get('similitudes', {})}"
        )
        estado["grabado"] = (audio, sr, resultado)

    @usuario.event_handler("on_user_turn_message_added")
    async def _texto(_agregador, mensaje):
        grabado, estado["grabado"] = estado["grabado"], None
        if not grabado:
            return
        audio, sr, resultado = grabado
        texto = (getattr(mensaje, "content", "") or "").strip()
        try:
            huellas.limpiar_turnos()
            huellas.guardar_turno(
                audio,
                sr,
                {"aparato": aparato, "texto": texto, "persona": resultado["persona"],
                 "seguridad": resultado["seguridad"], "similitudes": resultado.get("similitudes", {})},
            )
        except OSError as err:
            logger.warning("Could not keep the turn recording: {}", err)
