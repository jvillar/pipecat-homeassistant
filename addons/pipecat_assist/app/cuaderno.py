"""The notebook of what each satellite was asked and what came of it.

One row per request, with its steps (orders to Home Assistant, a lost session...) and the time of each, so a request
nobody answered can be understood afterwards without reading logs. Rows live in DATA_DIR/panel/cuaderno.db and each
request's audio in DATA_DIR/panel/audio; both are deleted after the configured days.
"""

from __future__ import annotations

import json
import sqlite3
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from loguru import logger

ESPERA_RESPUESTA_S = 20.0
ESPERA_PETICION_S = 15.0
# speaking again this soon after a pause, with nothing answered yet, is the same request
PAUSA_S = 4.0
PREVIO_MAX_S = 5

COLUMNAS = (
    "aparato", "inicio", "fin", "texto", "persona", "seguridad", "respuesta", "primera_voz", "cortada", "despertada",
    "marcada", "audio", "pasos", "parecido",
)


@dataclass
class Turno:
    aparato: str
    inicio: float
    id: int | None = None
    fin: float | None = None
    texto: str = ""
    persona: str = ""
    seguridad: str = ""
    respuesta: str = ""
    primera_voz: float | None = None
    cortada: bool = False
    despertada: bool = False
    marcada: bool = False
    audio: bool = False
    parecido: float | None = None  # to the person, or to whoever it sounds most like
    pasos: list[dict[str, Any]] = field(default_factory=list)

    def sin_contestar(self) -> bool:
        return not (self.respuesta or self.primera_voz or any(p["tipo"] == "orden" for p in self.pasos))


def resultado(t: Turno, ahora: float) -> str:
    """bien | cortada | fallo | sin_respuesta | nadie | en_curso"""

    if not t.texto:
        return "nadie" if ahora - max(t.inicio, t.fin or 0) > ESPERA_PETICION_S else "en_curso"
    if any(p.get("que") == "ignorada" for p in t.pasos):
        return "nadie"
    if any(p["tipo"] == "orden" and not p["ok"] for p in t.pasos):
        return "fallo"
    if t.respuesta or t.primera_voz:
        return "cortada" if t.cortada else "bien"
    ultimo = max([t.fin or t.inicio] + [p["t"] for p in t.pasos])
    return "sin_respuesta" if ahora - ultimo > ESPERA_RESPUESTA_S else "en_curso"


class Cuaderno:
    def __init__(self, carpeta: Path, *, dias_audio: int = 7, dias_texto: int = 90,
                 reloj: Callable[[], float] = time.time):
        self.carpeta = Path(carpeta)
        self.dias_audio = dias_audio
        self.dias_texto = dias_texto
        self.reloj = reloj
        self._limpiado = float("-inf")
        self._abierta: sqlite3.Connection | None = None

    @property
    def _db(self) -> sqlite3.Connection:
        # opened on first use: a full or broken disk must not stop the add-on from starting
        if self._abierta is None:
            (self.carpeta / "audio").mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.carpeta / "cuaderno.db", check_same_thread=False, isolation_level=None)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA secure_delete=ON")
            db.execute(
                "CREATE TABLE IF NOT EXISTS turnos (id INTEGER PRIMARY KEY AUTOINCREMENT, aparato TEXT, inicio REAL,"
                " fin REAL, texto TEXT, persona TEXT, seguridad TEXT, respuesta TEXT, primera_voz REAL, cortada INTEGER,"
                " despertada INTEGER, marcada INTEGER, audio INTEGER, pasos TEXT, parecido REAL)"
            )
            if "parecido" not in {f["name"] for f in db.execute("PRAGMA table_info(turnos)")}:
                db.execute("ALTER TABLE turnos ADD COLUMN parecido REAL")
            db.execute("CREATE INDEX IF NOT EXISTS turnos_inicio ON turnos (inicio)")
            db.execute("CREATE TABLE IF NOT EXISTS conexiones (aparato TEXT, t REAL, abierta INTEGER)")
            self._abierta = db
        return self._abierta

    def guardar(self, t: Turno) -> None:
        # `marcada` belongs to whoever reads the panel: a late write of the session must not undo it
        columnas = [c for c in COLUMNAS if t.id is None or c != "marcada"]
        valores = [json.dumps(t.pasos, ensure_ascii=False) if c == "pasos" else getattr(t, c) for c in columnas]
        if t.id is None:
            t.id = self._db.execute(
                f"INSERT INTO turnos ({', '.join(columnas)}) VALUES ({', '.join('?' * len(columnas))})", valores
            ).lastrowid
        else:
            self._db.execute(f"UPDATE turnos SET {', '.join(c + '=?' for c in columnas)} WHERE id=?", [*valores, t.id])

    def _turno(self, fila: sqlite3.Row) -> Turno:
        datos = {c: fila[c] for c in COLUMNAS}
        datos["pasos"] = json.loads(datos["pasos"] or "[]")
        for c in ("cortada", "despertada", "marcada", "audio"):
            datos[c] = bool(datos[c])
        return Turno(id=fila["id"], **datos)

    def leer(self, id_: int) -> Turno | None:
        fila = self._db.execute("SELECT * FROM turnos WHERE id=?", (id_,)).fetchone()
        return self._turno(fila) if fila else None

    def listar(self, *, vale: Callable[[Turno], bool] = lambda t: True, antes: int | None = None, cuantos: int = 40,
               desde: float = 0.0) -> list[Turno]:
        salida: list[Turno] = []
        for fila in self._db.execute(
            "SELECT * FROM turnos WHERE id < ? AND inicio >= ? ORDER BY id DESC", (antes or 2**62, desde)
        ):
            turno = self._turno(fila)
            if vale(turno):
                salida.append(turno)
                if len(salida) >= cuantos:
                    break
        return salida

    def marcar(self, id_: int, mal: bool) -> bool:
        return self._db.execute("UPDATE turnos SET marcada=? WHERE id=?", (mal, id_)).rowcount > 0

    def borrar(self, id_: int) -> bool:
        self.ruta_audio(id_).unlink(missing_ok=True)
        self.ruta_previo(id_).unlink(missing_ok=True)
        return self._db.execute("DELETE FROM turnos WHERE id=?", (id_,)).rowcount > 0

    def ruta_audio(self, id_: int) -> Path:
        return self.carpeta / "audio" / f"{int(id_)}.wav"

    def ruta_previo(self, id_: int) -> Path:
        """What was heard just before it woke up."""

        return self.carpeta / "audio" / f"{int(id_)}-previo.wav"

    def guardar_audio(self, id_: int, audio: bytes, sample_rate: int, previo: bool = False) -> None:
        with wave.open(str(self.ruta_previo(id_) if previo else self.ruta_audio(id_)), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(audio)

    def conexion(self, aparato: str, abierta: bool) -> None:
        self._db.execute("INSERT INTO conexiones VALUES (?, ?, ?)", (aparato, self.reloj(), abierta))

    def ultima_conexion(self, aparato: str) -> tuple[float, bool] | None:
        fila = self._db.execute(
            "SELECT t, abierta FROM conexiones WHERE aparato=? ORDER BY t DESC, rowid DESC LIMIT 1", (aparato,)
        ).fetchone()
        return (fila["t"], bool(fila["abierta"])) if fila else None

    def limpiar(self) -> None:
        """Delete what is older than the configured days; at most once an hour."""

        ahora = self.reloj()
        if ahora - self._limpiado < 3600:
            return
        self._limpiado = ahora
        for f in (self.carpeta / "audio").glob("*.wav"):
            if f.stat().st_mtime < ahora - self.dias_audio * 86400:
                f.unlink(missing_ok=True)
                if f.stem.isdigit():
                    self._db.execute("UPDATE turnos SET audio=0 WHERE id=?", (f.stem,))
        limite = ahora - self.dias_texto * 86400
        self._db.execute("DELETE FROM turnos WHERE inicio < ?", (limite,))
        self._db.execute("DELETE FROM conexiones WHERE t < ?", (limite,))


def _seguro(metodo):
    """The notebook only watches: a full disk or a bug in it must not break a conversation."""

    def envuelto(self, *args, **kwargs):
        try:
            return metodo(self, *args, **kwargs)
        except Exception as err:
            logger.warning("Panel notebook: {} failed: {!r}", metodo.__name__, err)

    return envuelto


class Apuntes:
    """Writes down one satellite's session as it happens."""

    def __init__(self, cuaderno: Cuaderno, aparato: str):
        self.cuaderno = cuaderno
        self.aparato = aparato
        self._actual: Turno | None = None
        self._responde: Turno | None = None
        self._previo = bytearray()

    def _ahora(self) -> float:
        return self.cuaderno.reloj()

    def _paso(self, t: Turno, tipo: str, **datos: Any) -> None:
        t.pasos.append({"t": self._ahora(), "tipo": tipo, **datos})
        self.cuaderno.guardar(t)

    def _nuevo(self, despertada: bool) -> None:
        self._soltar()
        self.cuaderno.limpiar()
        self._actual = Turno(aparato=self.aparato, inicio=self._ahora(), despertada=despertada)
        self.cuaderno.guardar(self._actual)

    def _soltar(self) -> None:
        # a noise after a reply: nobody called and there are no words, so there is nothing to tell
        t, self._actual = self._actual, None
        if t and not t.texto and not t.despertada and t.sin_contestar():
            self.cuaderno.borrar(t.id)

    @_seguro
    def abre(self) -> None:
        self.cuaderno.conexion(self.aparato, True)

    @_seguro
    def cierra(self) -> None:
        t = self._actual
        if t and t.texto and t.sin_contestar():
            self._paso(t, "nota", que="desconectada")
        self._soltar()
        self.cuaderno.conexion(self.aparato, False)

    @_seguro
    def despierta(self) -> None:
        t = self._actual
        if t and t.texto and t.sin_contestar() and self._ahora() - (t.fin or t.inicio) < ESPERA_RESPUESTA_S:
            self._paso(t, "nota", que="rellamada")
        self._nuevo(True)
        self._previo.clear()

    @_seguro
    def previo(self, trozo: bytes, sample_rate: int = 16000) -> None:
        """What the device heard before waking up, in pieces; an empty one is the end."""

        if trozo:
            if len(self._previo) < PREVIO_MAX_S * sample_rate * 2:
                self._previo += trozo
            return
        t, audio = self._actual, bytes(self._previo)
        self._previo.clear()
        if t and t.despertada and audio and self.cuaderno.dias_audio > 0:
            self.cuaderno.guardar_audio(t.id, audio, sample_rate, previo=True)

    @_seguro
    def empieza(self) -> None:
        t = self._actual
        sigue = t and t.sin_contestar() and (
            not t.texto or self._ahora() - (t.fin or t.inicio) < PAUSA_S
        )
        if not sigue:
            self._nuevo(False)

    @_seguro
    def termina(self) -> None:
        if self._actual:
            self._actual.fin = self._ahora()
            self.cuaderno.guardar(self._actual)

    @_seguro
    def quien(self, quien: dict[str, Any], audio: bytes = b"", sample_rate: int = 16000) -> None:
        t = self._actual
        if not t:
            return
        t.persona, t.seguridad = quien.get("persona", ""), quien.get("seguridad", "")
        t.parecido = max((quien.get("similitudes") or {}).values(), default=None)
        if audio and self.cuaderno.dias_audio > 0:
            self.cuaderno.guardar_audio(t.id, audio, sample_rate)
            t.audio = True
        self.cuaderno.guardar(t)

    @_seguro
    def oye(self, texto: str) -> None:
        t = self._actual
        if t and texto:
            t.texto = f"{t.texto} {texto}".strip()
            self._responde = None  # from here on, what it says answers this one
            self.cuaderno.guardar(t)

    @_seguro
    def orden(self, nombre: str, argumentos: dict[str, Any], ok: bool, respuesta: str, tardo_s: float) -> None:
        if self._actual:
            self._responde = self._actual
            self._paso(self._actual, "orden", nombre=nombre, argumentos=argumentos, ok=ok, respuesta=respuesta[:2000],
                       tardo=round(tardo_s, 2))

    @_seguro
    def habla(self) -> None:
        t = self._actual
        if t and t.fin:
            self._responde = t
            if t.primera_voz is None:
                t.primera_voz = self._ahora()
                self.cuaderno.guardar(t)

    @_seguro
    def dice(self, texto: str, cortada: bool) -> None:
        # a reply cut by a new call arrives when the new request is already open: it belongs to the one it answers
        t = self._responde or self._actual
        if t:
            t.respuesta = f"{t.respuesta} {texto}".strip()
            t.cortada = cortada
            self.cuaderno.guardar(t)

    @_seguro
    def nota(self, que: str, texto: str = "") -> None:
        t = self._actual
        if t and (t.texto or t.fin) and t.sin_contestar():
            self._paso(t, "nota", que=que, **({"texto": texto} if texto else {}))
