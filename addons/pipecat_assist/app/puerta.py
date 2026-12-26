"""Who may reach the add-on's HTTP port.

The runner listens on the house network because the satellites connect to it. They, and direct WebRTC offers, bring their
own token. Everything else (configuration, conversations, voices) is only for Home Assistant: its Core, on this same
machine, and people who come in through ingress. Of those, administrators reach everything and the people listed in the
`panel_users` option reach the panel only.
"""

from __future__ import annotations

import json
import time
from typing import Any, Awaitable, Callable, Iterable

from loguru import logger

INGRESS = "172.30.32.2"
ESTA_MAQUINA = {"127.0.0.1", "::1", "172.30.32.1"}
CON_CLAVE_PROPIA = {"/api/offer", "/api/assist/esphome", "/api/assist/browser/stream"}


def _con_clave_propia(camino: str) -> bool:
    return camino in CON_CLAVE_PROPIA or (camino.startswith("/sessions/") and camino.endswith("/api/offer"))


def _del_panel(camino: str) -> bool:
    return camino == "/panel" or camino.startswith(("/panel/", "/api/panel/"))


class Usuarios:
    """Home Assistant's users, kept for a few minutes."""

    def __init__(self, leer: Callable[[], Awaitable[list[dict[str, Any]]]], dura_s: float = 300.0):
        self._leer = leer
        self._dura = dura_s
        self._lista: list[dict[str, Any]] = []
        self._cuando = float("-inf")

    async def buscar(self, uid: str) -> dict[str, Any] | None:
        encontrado = self._en_lista(uid)
        if encontrado is None or time.monotonic() - self._cuando > self._dura:
            try:
                self._lista = await self._leer()
                self._cuando = time.monotonic()
            except Exception as err:  # Core restarting: the last list still says who is who
                logger.warning("Home Assistant users not available: {}", err)
            encontrado = self._en_lista(uid)
        return encontrado

    def _en_lista(self, uid: str) -> dict[str, Any] | None:
        return next((u for u in self._lista if u.get("id") == uid and u.get("is_active", True)), None)


async def leer_usuarios(url: str, token: str) -> list[dict[str, Any]]:
    import websockets

    async with websockets.connect(url, open_timeout=5, max_size=2**22) as ws:
        await ws.recv()
        await ws.send(json.dumps({"type": "auth", "access_token": token}))
        if json.loads(await ws.recv()).get("type") != "auth_ok":
            raise RuntimeError("authentication refused")
        await ws.send(json.dumps({"id": 1, "type": "config/auth/list"}))
        respuesta = json.loads(await ws.recv())
    if not respuesta.get("success"):
        raise RuntimeError(str(respuesta.get("error")))
    return respuesta["result"]


class Puerta:
    """ASGI middleware; it covers websockets too, which FastAPI's HTTP middleware does not."""

    def __init__(self, app: Any, *, usuarios: Usuarios, invitados: Callable[[], Iterable[str]]):
        self.app = app
        self.usuarios = usuarios
        self.invitados = invitados

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"} or await self._pasa(scope):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 4403})
            return
        cuerpo = b'{"detail":"Only through Home Assistant"}'
        await send({"type": "http.response.start", "status": 403,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(cuerpo)).encode())]})
        await send({"type": "http.response.body", "body": cuerpo})

    async def _pasa(self, scope) -> bool:
        camino = scope["path"]
        if _con_clave_propia(camino):
            return True
        origen = _direccion(scope.get("client"))
        if origen == INGRESS:
            return await self._pasa_persona(scope, camino)
        # Core may use the machine's own LAN address: then both ends of the connection are the same address
        return origen in ESTA_MAQUINA or (bool(origen) and origen == _direccion(scope.get("server")))

    async def _pasa_persona(self, scope, camino: str) -> bool:
        uid = dict(scope["headers"]).get(b"x-remote-user-id", b"").decode()
        persona = await self.usuarios.buscar(uid) if uid else None
        if persona is None:
            return False
        if persona.get("is_owner") or "system-admin" in persona.get("group_ids", []):
            scope["es_admin"] = True
            return True
        return _del_panel(camino) and bool({persona["id"], persona.get("name")} & set(self.invitados()))


def _direccion(extremo) -> str:
    return (extremo[0] if extremo else "").removeprefix("::ffff:")
