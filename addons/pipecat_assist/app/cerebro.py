"""The text engine of a satellite: hears a phrase, decides, obeys and answers.

Home Assistant tells it what the house is like and what can be asked of it (`Casa`), and is the one that obeys: this file
knows nothing about any house. Hearing and thinking start at the first short silence, but nothing is ordered or said
until the phrase is over; whoever keeps talking just makes it start again with the whole phrase.
"""

from __future__ import annotations

import array
import asyncio
import json
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from loguru import logger
from pipecat.audio.vad.vad_analyzer import VADState
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TTSTextFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.time import time_now_iso8601

DOMINIO = "pantallas"
MUESTRAS_VOZ = 24000
SILENCIO_CORTO_S = 0.2  # the detector's own silence: here the early work starts
FIN_DE_FRASE_S = 0.9  # measured with recordings: people stop 0.8 s in the middle of a request
ANTES_S = 0.8  # what is kept from before the detector noticed the voice
FRASE_MAX_S = 20.0
FRASE_SIN_NOMBRE_MAX_S = 8.0  # nobody has called it: people chatting would keep it listening
ARRANQUE_S = 0.4  # of speech in hand before the first word sounds
SIN_AUDIO_S = 2.5  # longer than a network hiccup: the device closed the microphone in the middle of a phrase
AVISO_S = 2.5
RENDIRSE_S = 8.0
MEMORIA_S = 300.0
MEMORIA_MAX = 40
VUELTAS = 3  # ask for a piece of data, correct a name that was not right, and answer
LLAMADA = (
    "They have just called you by your name, so this is for you: answer it, also if it is a greeting, a complaint, a joke or small talk, "
    "and if you do not understand it, say so briefly. Still, sometimes you wake up by mistake: ignore it if it is plainly the television, "
    "another language or a scrap of a conversation between other people."
)
SIN_NOMBRE = (
    "They have not said your name this time: you were still listening after your last answer. The person who was talking to you usually goes on, "
    "but others may be talking among themselves. It is for you if it is an order, a question you can deal with, a short answer, a correction or "
    "a detail about the last thing, or if it is said to someone («you») and would make sense said to a voice assistant: how are you, tell me "
    "something, you are clever or silly. Ignore it if it only makes sense between people: their own plans and things, errands, "
    "other people, what one of them did or has to do. This only tells you who is being spoken to, not what to do: a question is "
    "answered without changing anything, and an earlier order that was not carried out stays that way unless they repeat it now."
)
SIN_CASA = "Sorry, that did not work."


class Casa:
    """What Home Assistant tells and does, through the two actions of its integration."""

    def __init__(self, url: str, token: str, pantalla: str, transport: httpx.AsyncBaseTransport | None = None):
        # sessions are named after a Home Assistant action, which has no hyphens; ESPHome names have no underscores
        self._pantalla = pantalla.replace("_", "-")
        self._http = httpx.AsyncClient(
            base_url=url, headers={"Authorization": f"Bearer {token}"}, timeout=httpx.Timeout(12.0, connect=3.0), transport=transport
        )

    async def cierra(self) -> None:
        await self._http.aclose()

    async def _llama(self, accion: str, **datos: Any) -> dict[str, Any]:
        r = await self._http.post(f"services/{DOMINIO}/{accion}?return_response", json={"pantalla": self._pantalla, **datos})
        r.raise_for_status()
        return r.json()["service_response"]

    async def contexto(self, habla: str = "") -> dict[str, Any]:
        return await self._llama("voz_contexto", habla=habla)

    async def actua(self, herramienta: str, argumentos: dict[str, Any], habla: str, turno: int) -> dict[str, Any]:
        return await self._llama("voz_actuar", herramienta=herramienta, argumentos=argumentos, habla=habla, turno=turno)


@dataclass
class Memoria:
    """One screen's conversation: what was heard, what was really said and what was done."""

    hilo: deque[dict[str, str]] = field(default_factory=lambda: deque(maxlen=MEMORIA_MAX))
    turno: int = 0
    cuando: float = -math.inf

    def al_dia(self, ahora: float) -> None:
        if ahora - self.cuando > MEMORIA_S:
            self.hilo.clear()
        self.cuando = ahora

    def apunta(self, quien: str, texto: str) -> None:
        if texto:
            self.hilo.append({"role": quien, "content": texto})

    def pregunto(self) -> bool:
        return bool(self.hilo) and self.hilo[-1]["role"] == "assistant" and self.hilo[-1]["content"].rstrip(' »"').endswith("?")


# by device: the conversation survives a reconnection of its screen
MEMORIAS: dict[str, Memoria] = {}


@dataclass
class Frase:
    audio: bytearray
    callado: float | None = None  # when the last voice stopped
    firma: dict[str, Any] = field(default_factory=dict)
    anunciada: bool = False  # the device has been told that it is over
    voz: VozPreparada | None = None
    sin_nombre: bool = False  # caught after an answer: nobody has called it
    llena: bool = False  # as long as a phrase can be: what comes next is not added
    mandada: bool = False  # it has begun to be obeyed: from here on, new words are another phrase


class VozPreparada:
    """The answer the head expects to give, being spoken aside while the house obeys. Used only if it is what is said."""

    def __init__(self, texto: str, voz: AsyncIterator[bytes]):
        self.texto = texto
        self._cola: asyncio.Queue[bytes | Exception | None] = asyncio.Queue()
        self._tarea = asyncio.create_task(self._llena(voz))

    async def _llena(self, voz: AsyncIterator[bytes]) -> None:
        try:
            async for trozo in voz:
                self._cola.put_nowait(trozo)
            self._cola.put_nowait(None)
        except Exception as err:
            self._cola.put_nowait(err)

    async def suena(self) -> AsyncIterator[bytes]:
        try:
            while (trozo := await self._cola.get()) is not None:
                if isinstance(trozo, Exception):
                    raise trozo
                yield trozo
        finally:
            self.tira()

    def tira(self) -> None:
        self._tarea.cancel()


def consulta(clave: str, herramienta: str, argumentos: dict[str, Any], resultado: str) -> list[dict[str, str]]:
    return [
        {"type": "function_call", "call_id": clave, "name": herramienta, "arguments": json.dumps(argumentos, ensure_ascii=False)},
        {"type": "function_call_output", "call_id": clave, "output": resultado},
    ]


def junta(dichos: list[str]) -> str:
    return " ".join(dict.fromkeys(x for x in dichos if x))


def pitido(frecuencia: float = 660.0, segundos: float = 0.09, volumen: float = 0.12) -> bytes:
    n = int(MUESTRAS_VOZ * segundos)
    return array.array(
        "h", (int(32767 * volumen * math.sin(math.pi * i / n) * math.sin(2 * math.pi * frecuencia * i / MUESTRAS_VOZ)) for i in range(n))
    ).tobytes()


def es_ruido(texto: str, palabras: list[str]) -> bool:
    """No words, or the list of names it was given: that is what it writes down when there is nothing to hear."""

    dichas = [p for p in "".join(c if c.isalnum() else " " for c in texto.lower()).split()]
    if not dichas:
        return True
    dadas = [p for p in "".join(c if c.isalnum() else " " for c in " ".join(palabras).lower()).split()]
    return len(dichas) >= 5 and all(a in dadas for a in dichas)


class Cerebro(FrameProcessor):
    def __init__(
        self,
        ia: Any,
        casa: Any,
        vad: Any,
        aparato: str,
        *,
        firma: Callable[[bytes, int], dict[str, Any]] | None = None,
        al_terminar: Callable[[bytes, int, str, dict[str, Any]], None] | None = None,
        apuntes: Any = None,
        al_cerrar: Callable[[], None] | None = None,
        reloj: Callable[[], float] = time.monotonic,
        plazos: tuple[float, float] = (AVISO_S, RENDIRSE_S),
        fin_de_frase: float = FIN_DE_FRASE_S,
    ):
        super().__init__()
        self._ia, self._casa, self._vad, self._aparato = ia, casa, vad, aparato
        self._firma, self._al_terminar, self._apuntes, self._reloj = firma, al_terminar, apuntes, reloj
        self._plazos, self._fin_de_frase = plazos, fin_de_frase
        self._al_cerrar = al_cerrar
        self._ha_contestado = False  # since it was last called
        self._cerrada = False
        self._hz = 16000
        self._antes: deque[bytes] = deque()
        self._antes_bytes = 0
        self._con_voz = False
        self._frase: Frase | None = None
        self._ultimo_audio = -math.inf
        self._piensa: asyncio.Task | None = None
        self._atenciones: set[asyncio.Task] = set()  # the one being obeyed and, waiting for it, the next one
        self._vigila: asyncio.Task | None = None
        self._sueltas: set[asyncio.Task] = set()
        self._hablando = False
        self._suena_desde: float | None = None
        self._palabras: list[str] = []
        self._frases: dict[str, str] = {}
        self._estilo = ""

    # ---------------------------------------------------------------- pipeline

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._hz = frame.audio_in_sample_rate or self._hz
            self._vad.set_sample_rate(self._hz)
            self._vigila = asyncio.create_task(self._vigila_el_audio())
            self._suelta(self._prepara())
        elif isinstance(frame, InputAudioRawFrame):
            await self._oye(frame.audio)
            return
        elif isinstance(frame, BotStartedSpeakingFrame) and self._suena_desde is None:
            self._suena_desde = self._reloj()
        elif isinstance(frame, InterruptionFrame):
            self._olvida_la_frase()
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._cierra()
        await self.push_frame(frame, direction)

    async def _cierra(self) -> None:
        tareas = [t for t in (*self._atenciones, self._vigila, *self._sueltas) if t and t is not asyncio.current_task()]
        for t in tareas:
            t.cancel()
        await asyncio.gather(*tareas, return_exceptions=True)
        await self._ia.cierra()
        await self._casa.cierra()

    def _suelta(self, coro: Any) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._sueltas.add(t)
        t.add_done_callback(self._sueltas.discard)
        return t

    def despierta(self) -> None:
        """«Alexa»: whatever was going on is over."""

        self._olvida_la_frase()
        self._ha_contestado = self._cerrada = False
        self._antes.clear()
        self._antes_bytes = 0
        self._suelta(self._prepara())

    async def _prepara(self) -> None:
        """Before the first words: the connections open and the names of the house for the ear."""

        async def nombres() -> None:
            try:
                self._aprende(await self._casa.contexto())
            except (httpx.HTTPError, KeyError, ValueError) as err:
                logger.warning("The house does not answer yet: {}", type(err).__name__)

        await asyncio.gather(self._ia.calienta(), nombres())

    def _aprende(self, contexto: dict[str, Any]) -> dict[str, Any]:
        self._palabras, self._frases = contexto["palabras"], contexto.get("frases") or {}
        self._estilo = contexto.get("estilo") or ""
        return contexto

    # ---------------------------------------------------------------- the ear

    async def _oye(self, audio: bytes) -> None:
        self._ultimo_audio = self._reloj()
        if self._hablando or self._cerrada:  # its own voice, or what arrives until the device closes the microphone
            return
        estado = await self._vad.analyze_audio(audio)
        f = self._frase
        if f and not f.mandada and not f.llena:
            f.audio += audio
        self._antes.append(audio)
        self._antes_bytes += len(audio)
        while self._antes_bytes - len(self._antes[0]) >= ANTES_S * self._hz * 2:
            self._antes_bytes -= len(self._antes.popleft())
        if estado == VADState.SPEAKING and not self._con_voz:
            self._con_voz = True
            await self._empieza()
        elif estado == VADState.QUIET and self._con_voz:
            await self._calla()
        elif self._con_voz and f and not f.mandada and not f.llena:
            if len(f.audio) > (FRASE_SIN_NOMBRE_MAX_S if f.sin_nombre else FRASE_MAX_S) * self._hz * 2:
                f.llena = True
                self._atiendela(f, self._reloj() - self._fin_de_frase)  # no silence to wait for

    async def _empieza(self) -> None:
        f = self._frase
        if f and f.llena and not f.mandada:
            return
        if f and not f.mandada:  # it was only a pause: everything thought so far is thrown away
            self._deja_de_pensar()
            f.callado = None
            if f.anunciada:
                f.anunciada = False
                await self._anuncia(UserStartedSpeakingFrame())
            return
        self._frase = Frase(bytearray(b"".join(self._antes)), sin_nombre=self._ha_contestado)
        if self._apuntes is not None:
            self._apuntes.empieza()
        await self._anuncia(UserStartedSpeakingFrame())

    async def _calla(self) -> None:
        self._con_voz = False
        f = self._frase
        if f and not f.mandada and not f.llena:
            self._atiendela(f, self._reloj() - SILENCIO_CORTO_S)

    def _atiendela(self, f: Frase, callado: float) -> None:
        f.callado = callado
        anteriores = [t for t in self._atenciones if not t.done()]
        self._piensa = asyncio.create_task(self._atiende(f, anteriores))
        self._atenciones.add(self._piensa)
        self._piensa.add_done_callback(self._atenciones.discard)

    async def _vigila_el_audio(self) -> None:
        while True:
            await asyncio.sleep(0.2)
            if self._con_voz and self._reloj() - self._ultimo_audio > SIN_AUDIO_S:
                await self._calla()

    def _deja_de_pensar(self) -> None:
        if self._piensa and not self._piensa.done():
            self._piensa.cancel()

    def _olvida_la_frase(self) -> None:
        for t in self._atenciones:
            t.cancel()
        self._frase = None
        self._con_voz = False

    def _deja_de_escuchar(self) -> None:
        """People are talking among themselves: what they say next is not for it either."""

        if self._memoria().pregunto():  # it is still waiting for its answer
            return
        for t in self._atenciones - {asyncio.current_task()}:
            t.cancel()
        self._frase, self._con_voz, self._cerrada = None, False, True
        if self._al_cerrar is not None:
            self._al_cerrar()

    async def _anuncia(self, frame: Frame) -> None:
        await self.push_frame(frame)

    # ---------------------------------------------------------------- one phrase

    async def _atiende(self, f: Frase, anteriores: list[asyncio.Task]) -> None:
        if anteriores:  # the previous phrase is being obeyed: one thing at a time
            await asyncio.wait(anteriores)
        try:
            pensado = asyncio.create_task(self._piensa_en(f))
            aviso = asyncio.create_task(self._avisa(f))
            try:
                await asyncio.sleep(max(0.0, f.callado + self._fin_de_frase - self._reloj()))
                f.anunciada = True
                if self._apuntes is not None:
                    self._apuntes.termina()
                await self._anuncia(UserStoppedSpeakingFrame())
                texto, decision = await asyncio.wait_for(pensado, max(0.1, f.callado + self._plazos[1] - self._reloj()))
                f.mandada = True
            finally:
                aviso.cancel()
                pensado.cancel()
            await self._contesta(f, texto, decision)
        except asyncio.CancelledError:
            raise
        except Exception as err:
            f.mandada = True
            logger.warning("The phrase could not be answered: {!r}", err)
            if self._apuntes is not None:
                self._apuntes.nota("error", type(err).__name__)
            await self._di(self._frases.get("fallo") or SIN_CASA)
        finally:
            if f.voz:
                f.voz.tira()
                f.voz = None
            if self._frase is f and f.mandada:
                self._frase = None

    async def _avisa(self, f: Frase) -> None:
        await asyncio.sleep(max(0.0, f.callado + self._plazos[0] - self._reloj()))
        await self.push_frame(OutputAudioRawFrame(pitido(), MUESTRAS_VOZ, 1))  # not an answer: the device keeps waiting

    async def _piensa_en(self, f: Frase) -> tuple[str, Any]:
        audio = bytes(f.audio)

        async def situa() -> dict[str, Any]:
            if self._firma is not None:
                f.firma = await asyncio.to_thread(self._firma, audio, self._hz)
            return self._aprende(await self._casa.contexto(self._quien(f)))

        t = self._reloj()
        contexto = asyncio.create_task(situa())
        try:
            texto = await self._ia.oye(audio, self._hz, self._palabras)
            oido = self._reloj()
            if es_ruido(texto, self._palabras):
                return "", None
            c = await contexto
        finally:
            contexto.cancel()
        memoria = self._memoria()
        nota = {"role": "developer", "content": SIN_NOMBRE if f.sin_nombre else LLAMADA}
        d = await self._ia.decide(f"{c['instrucciones']}\n{c['estado']}", [*memoria.hilo, nota, {"role": "user", "content": texto}], c["herramientas"])
        logger.info("Text engine {}: heard in {:.2f} s, decided in {:.2f} s", self._aparato, oido - t, self._reloj() - oido)
        propone = junta([str(a.get("decir") or "") for _, a in d.llamadas]) if d.llamadas else d.texto
        if propone:
            f.voz = VozPreparada(propone, self._ia.habla(propone, self._estilo))
        return texto, (c, d)

    def _memoria(self) -> Memoria:
        m = MEMORIAS.setdefault(self._aparato, Memoria())
        m.al_dia(self._reloj())
        return m

    @staticmethod
    def _quien(f: Frase) -> str:
        return f.firma.get("persona", "") if f.firma.get("seguridad") == "segura" else ""

    async def _contesta(self, f: Frase, texto: str, decidido: Any) -> None:
        if self._apuntes is not None:
            self._apuntes.quien(f.firma, bytes(f.audio), self._hz)
        if texto and self._al_terminar is not None:
            self._suelta(asyncio.to_thread(self._al_terminar, bytes(f.audio), self._hz, texto, f.firma))
        ignora = next((a for n, a in decidido[1].llamadas if n == "ignorar"), None) if decidido else None
        if decidido and ignora is not None and len(decidido[1].llamadas) == 1:
            logger.info("Conversation {} not for the assistant: {}", self._aparato, texto)
            if self._apuntes is not None:
                self._apuntes.oye(texto)
                self._apuntes.nota("ignorada", str(ignora.get("motivo") or ""))
            decidido = None
            if f.sin_nombre:
                self._deja_de_escuchar()
        await self._anuncia(TranscriptionFrame(texto if decidido else "", self._aparato, time_now_iso8601(), finalized=True))
        if not decidido:
            return
        logger.info("Conversation {} user: {}", self._aparato, texto)
        if self._apuntes is not None:
            self._apuntes.oye(texto)
        memoria = self._memoria()
        memoria.turno += 1
        memoria.apunta("user", texto)
        # a new «Alexa» silences the answer, but what is already being ordered is finished and remembered
        await self._di(await asyncio.shield(self._suelta(self._obedece(f, memoria, *decidido))), f.voz)

    async def _obedece(self, f: Frase, memoria: Memoria, contexto: dict[str, Any], d: Any) -> str:
        """What there is to say once everything asked for has been done."""

        # within the phrase, each result goes with its call: as a loose note it does not see that it already has the answer
        antes, consultas = list(memoria.hilo), []
        for vuelta in range(VUELTAS):
            dichos, falta = [], False
            for herramienta, argumentos in d.llamadas:
                if herramienta == "ignorar":
                    continue
                t = self._reloj()
                r = await self._casa.actua(herramienta, argumentos, self._quien(f), memoria.turno)
                dato = r.get("dato")
                if self._apuntes is not None:
                    self._apuntes.orden(herramienta, argumentos, True, dato or r["hecho"], self._reloj() - t)
                memoria.apunta("developer", dato or r["hecho"])
                consultas += consulta(f"c{len(consultas)}", herramienta, argumentos, dato or r["hecho"])
                falta = falta or bool(dato)
                dichos.append(r["decir"])
            if not falta:
                # with orders, what the house says is the truth; the text around them was written before doing anything
                return junta(dichos) if d.llamadas else d.texto
            if vuelta + 1 == VUELTAS:
                break
            c = self._aprende(await self._casa.contexto(self._quien(f)))
            d = await asyncio.wait_for(
                self._ia.decide(f"{c['instrucciones']}\n{c['estado']}", [*antes, *consultas], c["herramientas"]), self._plazos[1]
            )
        return self._frases.get("fallo") or SIN_CASA

    # ---------------------------------------------------------------- the voice

    async def _di(self, texto: str, preparada: VozPreparada | None = None) -> None:
        if not texto:  # nothing to say (stop, for instance): the device goes back to listening
            await self._anuncia(TranscriptionFrame("", self._aparato, time_now_iso8601(), finalized=True))
            return
        logger.info("Conversation {} assistant: {}", self._aparato, texto)
        self._hablando, self._suena_desde, segundos, entero = True, None, 0.0, False
        if self._con_voz:  # the rest of what they were saying will not be heard
            self._con_voz, self._frase = False, None
        try:
            await self.push_frame(TTSStartedFrame())
            await self.push_frame(TTSTextFrame(texto, "sentence"))
            try:
                voz = preparada.suena() if preparada and preparada.texto == texto else self._ia.habla(texto, self._estilo)
                async for trozo in _con_arranque(voz):
                    segundos += len(trozo) / 2 / MUESTRAS_VOZ
                    await self.push_frame(TTSAudioRawFrame(trozo, MUESTRAS_VOZ, 1))
            except Exception as err:
                logger.warning("The answer could not be spoken: {!r}", err)
                if not segundos:  # at least something sounds: silence would look like it had not heard
                    segundos = 0.3
                    await self.push_frame(TTSAudioRawFrame(pitido(330) + pitido(260), MUESTRAS_VOZ, 1))
            empezo = self._suena_desde if self._suena_desde is not None else self._reloj()
            await asyncio.sleep(max(0.0, empezo + segundos - self._reloj()))
            await self.push_frame(TTSStoppedFrame())  # when it ends in the device, not when it has been sent
            entero = True
        finally:
            self._ha_contestado = True
            sonado = 0.0 if self._suena_desde is None else self._reloj() - self._suena_desde
            self._hablando = False
            dicho = texto if entero else _hasta(texto, sonado, segundos)
            memoria = self._memoria()
            if dicho:
                memoria.apunta("assistant", dicho if entero else f"{dicho}…")
            if self._apuntes is not None:
                self._apuntes.dice(dicho, not entero)


async def _con_arranque(voz: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """The service sends a crumb of speech and then pauses: nothing is let out until there is enough to cover it."""

    junto: bytes | None = b""
    async for trozo in voz:
        if junto is None:
            yield trozo
        else:
            junto += trozo
            if len(junto) >= ARRANQUE_S * 2 * MUESTRAS_VOZ:
                yield junto
                junto = None
    if junto:
        yield junto


def _hasta(texto: str, sonado: float, segundos: float) -> str:
    """The words that had time to sound."""

    palabras = texto.split()
    ritmo = max(segundos, len(texto) / 16)  # the rest of the audio may not have arrived when it was cut
    return " ".join(palabras[: int(len(palabras) * min(1.0, sonado / ritmo))])
