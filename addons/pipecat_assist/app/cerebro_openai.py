"""The three OpenAI calls behind the text engine: hear a phrase, decide, and speak. One persistent connection."""

from __future__ import annotations

import asyncio
import io
import json
import re
import wave
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DE_FUERA_MAX = 700  # letters of an answer from the Internet


class PeticionRechazada(RuntimeError):
    """OpenAI answered, but not with what was asked."""


@dataclass
class Decision:
    llamadas: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    texto: str = ""
    uso: dict[str, Any] = field(default_factory=dict)


@dataclass
class Encontrado:
    texto: str
    fuente: str = ""


def _para_decir(texto: str) -> str:
    """The links come even when asked not to."""

    texto = re.sub(r"\s*\(\s*(?:\[[^\]]*\]\([^)]*\)[\s,;]*)+\)", "", texto)
    texto = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", texto)
    texto = re.sub(r"\s*\(?(?:https?://|www\.)[^\s)]+\)?", "", texto)
    texto = " ".join(re.sub(r"[*_`#]+|^\s*[-•]\s+", "", texto, flags=re.M).split())
    if len(texto) > DE_FUERA_MAX:
        corto = texto[:DE_FUERA_MAX]
        texto = corto[: corto.rfind(". ") + 1] or corto.rsplit(" ", 1)[0]
    return texto


def _wav(audio: bytes, sample_rate: int) -> bytes:
    fichero = io.BytesIO()
    with wave.open(fichero, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(audio)
    return fichero.getvalue()


class OpenAI:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "",
        modelo: str,
        modelo_oido: str,
        modelo_voz: str,
        voz: str,
        idioma: str = "",
        esfuerzo: str = "low",
        rapido: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._modelo, self._modelo_oido, self._modelo_voz = modelo, modelo_oido, modelo_voz
        self._voz, self._idioma, self._esfuerzo, self._rapido = voz, idioma.split("-")[0], esfuerzo, rapido
        # connections outlive the silence between two phrases: opening one costs as much as hearing the phrase
        self._http = httpx.AsyncClient(
            base_url=(base_url or DEFAULT_BASE_URL).rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(20.0, connect=4.0),
            limits=httpx.Limits(keepalive_expiry=240.0),
            transport=transport,
        )

    async def cierra(self) -> None:
        await self._http.aclose()

    async def calienta(self) -> None:
        """Open the connections while the person is still talking."""

        async def abre() -> None:
            try:
                await self._http.get("models/" + self._modelo_oido)
            except httpx.HTTPError:
                pass

        await asyncio.gather(abre(), abre())

    async def _pide(self, ruta: str, **peticion: Any) -> dict[str, Any]:
        for intento in (0, 1):
            try:
                r = await self._http.post(ruta, **peticion)
            except httpx.TransportError:  # a kept connection the other end had already closed
                if intento:
                    raise
                continue
            if r.status_code in {429, 500, 502, 503} and not intento:
                await asyncio.sleep(0.2)
                continue
            break
        if r.is_error:
            raise PeticionRechazada(f"{ruta} HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    async def oye(self, audio: bytes, sample_rate: int, palabras: list[str]) -> str:
        datos: dict[str, Any] = {"model": self._modelo_oido}
        if self._idioma:
            datos["languages[]"] = [self._idioma]
        if palabras:
            datos["keywords[]"] = palabras
        r = await self._pide("audio/transcriptions", data=datos, files={"file": ("a.wav", _wav(audio, sample_rate), "audio/wav")})
        return str(r.get("text") or "").strip()

    async def decide(self, instrucciones: str, conversacion: list[dict[str, str]], herramientas: list[dict[str, Any]]) -> Decision:
        cuerpo: dict[str, Any] = {
            "model": self._modelo,
            "instructions": instrucciones,
            "input": conversacion,
            "tools": herramientas,
            "reasoning": {"effort": self._esfuerzo},
            "store": False,
        }
        if self._rapido:
            cuerpo["service_tier"] = "priority"
        r = await self._pide("responses", json=cuerpo)
        d = Decision(uso=r.get("usage") or {})
        for x in r.get("output") or []:
            if x.get("type") == "function_call":
                d.llamadas.append((x["name"], json.loads(x["arguments"] or "{}")))
            elif x.get("type") == "message":
                d.texto = " ".join([d.texto, *(y.get("text", "") for y in x.get("content") or [])]).strip()
        return d

    async def busca(self, pregunta: str, instrucciones: str, sitio: dict[str, str]) -> Encontrado:
        """Ask the Internet. Whoever reads the pages knows only the question: nothing of the house, and no tool to change it."""

        cuerpo: dict[str, Any] = {
            "model": self._modelo,
            "instructions": instrucciones,
            "input": pregunta,
            "tools": [{"type": "web_search", "search_context_size": "low", "user_location": {"type": "approximate", **sitio}}],
            "tool_choice": "required",
            "reasoning": {"effort": "low"},
            "store": False,
        }
        if self._rapido:
            cuerpo["service_tier"] = "priority"
        r = await self._pide("responses", json=cuerpo)
        trozos = [y for x in r.get("output") or [] if x.get("type") == "message" for y in x.get("content") or []]
        citas = [a["url"] for y in trozos for a in y.get("annotations") or [] if a.get("url")]
        fuente = (urlsplit(citas[0]).hostname or "").removeprefix("www.") if citas else ""
        return Encontrado(_para_decir(" ".join(y.get("text", "") for y in trozos)), fuente)

    async def habla(self, texto: str, estilo: str = "") -> AsyncIterator[bytes]:
        """PCM16 mono at 24 kHz, as it arrives."""

        cuerpo = {"model": self._modelo_voz, "voice": self._voz, "input": texto, "response_format": "pcm"}
        if estilo:
            cuerpo["instructions"] = estilo
        async with self._http.stream("POST", "audio/speech", json=cuerpo) as r:
            if r.is_error:
                raise PeticionRechazada(f"audio/speech HTTP {r.status_code}: {(await r.aread())[:300]!r}")
            suelto = b""
            async for trozo in r.aiter_bytes():
                trozo = suelto + trozo
                par = len(trozo) - len(trozo) % 2
                suelto = trozo[par:]
                if par:
                    yield trozo[:par]
