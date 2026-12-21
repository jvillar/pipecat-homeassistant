"""The Home Assistant area a satellite speaks from, so «turn off» with no room means that room."""

from __future__ import annotations

import re

import httpx
from loguru import logger

_ID = re.compile(r"[a-z0-9_]+")

# The screen's «default room» selector (select.<client_id>_habitacion_por_defecto) if it has one; if not, the area of
# the first entity named after the device (`*.<client_id>_*`: ESPHome names every entity that way).
_PLANTILLA = (
    "{{% set elegida = states('select.{id}_habitacion_por_defecto') %}}"
    "{{% if elegida not in ['unknown', 'unavailable', ''] %}}{{{{ elegida }}}}{{% else %}}"
    "{{% set ns = namespace(a='') %}}"
    "{{% for s in states if not ns.a and s.entity_id.split('.')[1].startswith('{id}_') %}}"
    "{{% set ns.a = area_name(s.entity_id) or '' %}}{{% endfor %}}{{{{ ns.a }}}}{{% endif %}}"
)


async def area_del_aparato(cliente: httpx.AsyncClient, client_id: str) -> str | None:
    """Name of the area of the device, or None if it has none or Home Assistant does not answer."""

    if not _ID.fullmatch(client_id or ""):
        return None
    try:
        respuesta = await cliente.post("/template", json={"template": _PLANTILLA.format(id=client_id)})
        respuesta.raise_for_status()
    except httpx.HTTPError as err:
        logger.warning("Area of satellite {} not available: {}", client_id, err)
        return None
    return respuesta.text.strip() or None


def instrucciones_con_habitacion(texto: str, area: str | None) -> str:
    if not area:
        return texto
    return f"{texto}\n\nHablas desde: {area}. Si no se nombra la habitación, es esta."


def aparato_de_sesion(client_id: str) -> str:
    """Pipecat names a session `<flow>:<device>`; the device name is what Home Assistant knows."""

    return client_id.split(":", 1)[1] if ":" in client_id else client_id
