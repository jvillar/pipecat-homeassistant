"""The house panel: how every satellite is doing and what came of each request.

Served under /panel/ through Home Assistant's ingress (app/puerta.py decides who gets in). It speaks Spanish, like the
house it is for; nothing about a particular house is written here.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse

from app.cuaderno import Cuaderno, Turno, resultado

PAGINA = Path(__file__).parent / "panel_ui"
SIN_CACHE = {"Cache-Control": "no-store"}
LENTA_S = 3.0
WIFI_FLOJA = -75
DIA_S = 86400
MAL = {"fallo", "sin_respuesta"}

# Satellites running our ESPHome program publish `sensor.<device>_estado_de_la_voz`; the rest hang from the same name.
PLANTILLA_APARATOS = """
{%- set ns = namespace(l=[]) -%}
{%- for s in states.sensor if s.entity_id.endswith('_estado_de_la_voz') -%}
{%- set id = s.entity_id[7:-17] -%}
{%- set ns.l = ns.l + [{
  'id': id, 'fase': s.state, 'area': area_name(s.entity_id) or device_attr(s.entity_id, 'name'),
  'habitacion': states('select.' ~ id ~ '_habitacion_por_defecto'),
  'wifi': states('sensor.' ~ id ~ '_senal_wi_fi') | int(none),
  'volumen': states('number.' ~ id ~ '_volumen') | int(none)}] -%}
{%- endfor -%}
{{ ns.l | to_json }}"""

NOTAS = {
    "session_ended": ("La conexión con OpenAI se cortó.", True),
    "turn_repeated": ("Se abre otra conexión y se repite la petición.", False),
    "reopen_failed": ("No se pudo volver a conectar con OpenAI.", True),
    "rellamada": ("Vuelves a llamarla antes de que conteste.", True),
    "desconectada": ("La pantalla se desconecta.", True),
}


def _bonito(nombre: str) -> str:
    return nombre.split("__")[-1].removeprefix("voz_").replace("_", " ").strip().capitalize()


def _lista(valor: Any) -> str:
    return ", ".join(map(str, valor)) if isinstance(valor, list) else str(valor)


def contar_orden(nombre: str, args: dict[str, Any]) -> str:
    """An order in words: «Apaga: Salón», «Clima habitacion: despacho, enfriar, 23»."""

    corto = nombre.split("__")[-1]
    sitio = _lista(args.get("name") or args.get("area") or args.get("floor") or args.get("domain") or "").strip()
    if corto in {"HassTurnOn", "HassTurnOff"}:
        return f"{'Enciende' if corto == 'HassTurnOn' else 'Apaga'}: {sitio or 'sin decir qué'}"
    if corto == "GetLiveContext":
        return "Mira cómo está la casa" + (f": {sitio}" if sitio else "")
    valores = ", ".join(_lista(v) for v in args.values() if v not in (None, "", [], {}))
    return _bonito(nombre) + (f": {valores}" if valores else "")


def quien(t: Turno) -> str:
    nombre = "Voz sin reconocer" if not t.persona else t.persona if t.seguridad == "segura" else f"¿{t.persona}?"
    return nombre if t.parecido is None else f"{nombre} ({max(0, round(t.parecido * 100))} %)"


def pasos(t: Turno) -> list[dict[str, Any]]:
    """The request told in order. `t` is seconds from the end of the user's words, None before that."""

    fin = t.fin or t.inicio
    filas = []
    if t.despertada:
        filas.append((t.inicio, "Oye «Alexa».", False, None))
    else:
        filas.append((t.inicio, "Nadie la llama: seguía escuchando después de contestar.", False, None))
    if t.texto:
        filas.append((fin, "Terminas de hablar.", False, None))
    elif t.fin:
        filas.append((fin, "Oye algo, pero ninguna palabra.", False, None))
    for p in t.pasos:
        if p["tipo"] == "orden":
            detalle = {"orden": p["nombre"], "datos": p["argumentos"], "respuesta": p["respuesta"], "tardo": p["tardo"]}
            texto = contar_orden(p["nombre"], p["argumentos"])
            filas.append((p["t"], texto + ("." if p["ok"] else ". Home Assistant dice que no pudo."), not p["ok"], detalle))
        else:
            texto, mal = NOTAS.get(p["que"], (f"Error: {p.get('texto') or p['que']}", True))
            filas.append((p["t"], texto, mal, None))
    if t.primera_voz:
        filas.append((t.primera_voz, "Empieza a contestar.", False, None))
    filas.sort(key=lambda f: f[0])
    return [{"hora": f[0], "t": round(f[0] - fin, 1) if f[0] >= fin else None, "texto": f[1], "mal": f[2],
             "detalle": f[3]} for f in filas]


def por_que(t: Turno, res: str) -> str:
    """Why it went this way, only from what was written down."""

    notas = {p["que"] for p in t.pasos if p["tipo"] == "nota"}
    ordenes = [p for p in t.pasos if p["tipo"] == "orden"]
    if res == "nadie":
        return "Se despertó y no llegó ninguna petición. Pudo ser la tele, una conversación o que nadie siguió hablando."
    if res == "en_curso":
        return "Está en ello."
    if res == "fallo":
        mala = next(p for p in ordenes if not p["ok"])
        return f"Te entendió, pero Home Assistant no pudo hacerlo ({contar_orden(mala['nombre'], mala['argumentos'])})."
    if res == "sin_respuesta":
        if "session_ended" in notas:
            return "La conexión con OpenAI se cortó justo entonces" + (
                ", y ni repitiendo la petición contestó." if "turn_repeated" in notas else " y la petición se perdió."
            )
        if "rellamada" in notas:
            return "Volviste a llamarla antes de que contestara."
        if "desconectada" in notas:
            return "La pantalla se quedó sin conexión antes de contestar."
        if ordenes:
            return "Hizo lo que pediste, pero no lo dijo."
        return "No contestó y no quedó anotado ningún motivo."
    if res == "cortada":
        return "Contestó, y se la cortó mientras hablaba."
    if "turn_repeated" in notas:
        return "La conexión se cortó, se repitió la petición sola y contestó."
    if tardo(t) and tardo(t) > LENTA_S:
        return f"Fue bien, pero tardó {coma(tardo(t))} s en empezar a contestar."
    return "Fue bien."


def tardo(t: Turno) -> float | None:
    return round(t.primera_voz - t.fin, 1) if t.primera_voz and t.fin else None


def coma(n: float) -> str:
    return f"{n:.1f}".replace(".", ",")


def ficha(t: Turno, ahora: float, nombres: dict[str, str]) -> dict[str, Any]:
    res = resultado(t, ahora)
    return {"id": t.id, "aparato": nombres.get(t.aparato, t.aparato), "inicio": t.inicio, "texto": t.texto,
            "quien": quien(t) if t.texto else "", "resultado": res, "tardo": tardo(t), "marcada": t.marcada,
            "respuesta": t.respuesta, "audio": t.audio, "llamada": t.despertada}


FILTROS: dict[str, Callable[[Turno, str], bool]] = {
    "todo": lambda t, r: True,
    "mal": lambda t, r: r in MAL or t.marcada,
    "nadie": lambda t, r: r == "nadie",
    "bien": lambda t, r: r in {"bien", "cortada"} and not t.marcada,
}


def rutas(cuaderno: Cuaderno, aparatos_de_ha: Callable[[], Awaitable[list[dict[str, Any]]]]) -> APIRouter:
    r = APIRouter()
    ultimo: dict[str, Any] = {"t": float("-inf"), "aparatos": [], "ok": False}

    async def aparatos() -> tuple[list[dict[str, Any]], bool]:
        if time.monotonic() - ultimo["t"] > 1.5:
            ultimo["t"] = time.monotonic()
            try:
                ultimo.update(aparatos=await aparatos_de_ha(), ok=True)
            except Exception:
                ultimo["ok"] = False
        return ultimo["aparatos"], ultimo["ok"]

    def nombre(a: dict[str, Any]) -> str:
        elegida = a.get("habitacion")
        return elegida if elegida not in (None, "", "unknown", "unavailable") else a.get("area") or a["id"]

    async def nombres() -> dict[str, str]:
        return {a["id"]: nombre(a) for a in (await aparatos())[0]}

    def uno(id_: int) -> Turno:
        t = cuaderno.leer(id_)
        if t is None:
            raise HTTPException(status_code=404, detail="Esa petición ya no está")
        return t

    @r.get("/panel", include_in_schema=False)
    async def sin_barra():
        return RedirectResponse("panel/")

    @r.get("/panel/", include_in_schema=False)
    async def pagina():
        return FileResponse(PAGINA / "index.html", headers=SIN_CACHE)

    @r.get("/panel/{fichero}", include_in_schema=False)
    async def recurso(fichero: str):
        if fichero not in {"panel.js", "panel.css"}:
            raise HTTPException(status_code=404)
        return FileResponse(PAGINA / fichero, headers=SIN_CACHE)

    @r.get("/api/panel/ahora")
    async def ahora(request: Request):
        lista, ha_ok = await aparatos()
        t0 = cuaderno.reloj()
        salida, mirar = [], []
        for a in lista:
            suyo = lambda t, id_=a["id"]: t.aparato == id_ and bool(t.texto)  # noqa: E731
            ultima = next(iter(cuaderno.listar(vale=suyo, cuantos=1)), None)
            conexion = cuaderno.ultima_conexion(a["id"])
            sin_conexion = a["fase"] == "unavailable" or (conexion is not None and not conexion[1])
            salida.append({
                "id": a["id"], "nombre": nombre(a), "fase": "sin_conexion" if sin_conexion else a["fase"],
                "desde": conexion[0] if sin_conexion and conexion and not conexion[1] else None,
                "wifi": a.get("wifi"), "volumen": a.get("volumen"),
                "ultima": ficha(ultima, t0, {}) if ultima else None,
            })
            if sin_conexion:
                mirar.append({"tipo": "sin_conexion", "titulo": f"{nombre(a)}: sin conexión",
                              "texto": "Comprueba que tiene corriente y wifi."})
            elif a.get("wifi") is not None and a["wifi"] < WIFI_FLOJA:
                mirar.append({"tipo": "wifi", "titulo": f"{nombre(a)}: wifi floja ({a['wifi']} dBm)",
                              "texto": "Por debajo de −75 la voz puede cortarse o tardar más."})
        n = {a["id"]: nombre(a) for a in lista}
        fallos = cuaderno.listar(vale=lambda t: resultado(t, t0) in MAL, desde=t0 - DIA_S, cuantos=5)
        for t in fallos:
            que = "se quedó sin respuesta" if resultado(t, t0) == "sin_respuesta" else "no se pudo hacer"
            mirar.append({"tipo": "turno", "id": t.id, "titulo": f"Una petición {que}",
                          "texto": f"{n.get(t.aparato, t.aparato)}, {datetime.fromtimestamp(t.inicio):%H:%M}. «{t.texto}»"})
        hoy = cuaderno.listar(desde=t0 - DIA_S, cuantos=2000)
        cuenta = [resultado(t, t0) for t in hoy]
        return {"ha": ha_ok, "aparatos": salida, "mirar": mirar, "admin": bool(request.scope.get("es_admin")),
                "dia": {"peticiones": sum(1 for t in hoy if t.texto), "sin_querer": cuenta.count("nadie"),
                        "mal": sum(1 for c in cuenta if c in MAL)},
                "guarda": {"audio": cuaderno.dias_audio, "texto": cuaderno.dias_texto}}

    @r.get("/api/panel/turnos")
    async def turnos(filtro: str = "todo", antes: int | None = None, busca: str = "", aparato: str = ""):
        pasa = FILTROS.get(filtro)
        if pasa is None:
            raise HTTPException(status_code=400, detail="Filtro desconocido")
        t0, palabra = cuaderno.reloj(), busca.strip().casefold()
        lista = cuaderno.listar(
            antes=antes, cuantos=41,
            vale=lambda t: pasa(t, resultado(t, t0)) and (not aparato or t.aparato == aparato)
            and (not palabra or palabra in f"{t.texto} {t.respuesta} {t.persona}".casefold()),
        )
        n = await nombres()
        return {"turnos": [ficha(t, t0, n) for t in lista[:40]], "hay_mas": len(lista) > 40}

    @r.get("/api/panel/turnos/{id_}")
    async def turno(id_: int):
        t, t0 = uno(id_), cuaderno.reloj()
        return {**ficha(t, t0, await nombres()), "previo": cuaderno.ruta_previo(id_).exists(), "pasos": pasos(t), "por_que": por_que(t, resultado(t, t0))}

    @r.get("/api/panel/turnos/{id_}/audio")
    async def audio(id_: int):
        ruta = cuaderno.ruta_audio(id_)
        if not ruta.exists():
            raise HTTPException(status_code=404, detail="El audio ya se borró")
        return FileResponse(ruta, media_type="audio/wav", headers=SIN_CACHE)

    @r.get("/api/panel/turnos/{id_}/previo")
    async def previo(id_: int):
        ruta = cuaderno.ruta_previo(id_)
        if not ruta.exists():
            raise HTTPException(status_code=404, detail="El audio ya se borró")
        return FileResponse(ruta, media_type="audio/wav", headers=SIN_CACHE)

    @r.post("/api/panel/turnos/{id_}/marca")
    async def marca(id_: int, request: Request):
        uno(id_)
        cuaderno.marcar(id_, (await request.json()).get("mal") is True)
        return {"ok": True}

    @r.delete("/api/panel/turnos/{id_}")
    async def borra(id_: int):
        uno(id_)
        cuaderno.borrar(id_)
        return {"ok": True}

    return r


def leer_opciones(ruta: Path = Path("/data/options.json")) -> dict[str, Any]:
    try:
        return json.loads(ruta.read_text())
    except (FileNotFoundError, ValueError):
        return {}
