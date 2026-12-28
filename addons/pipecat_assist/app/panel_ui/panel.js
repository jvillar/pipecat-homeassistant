const $ = (id) => document.getElementById(id)
const API = '../api/panel/'
const FASES = { idle: 'Di «Alexa»', listening: 'Te escucho…', thinking: 'Pensando…', speaking: 'Hablando', thanks: 'Di «Alexa»', sin_conexion: 'Sin conexión' }
const RES = { bien: 'Contestada', cortada: 'Cortada mientras contestaba', fallo: 'No se pudo hacer', sin_respuesta: 'Sin respuesta', nadie: 'Se despertó sola', en_curso: 'En curso' }
const estado = { ir: 'ahora', filtro: 'todo', id: null, turnos: [], mas: false, firma: '' }

// Todo lo que viene de fuera (lo que alguien dijo, sobre todo) entra como texto, nunca como HTML.
function h(etiqueta, props, ...hijos) {
  const el = document.createElement(etiqueta)
  for (const [k, v] of Object.entries(props || {})) {
    if (k.startsWith('on')) el.addEventListener(k.slice(2), v)
    else if (v !== false && v != null) el.setAttribute(k, v)
  }
  el.append(...hijos.filter((x) => x != null && x !== false))
  return el
}
const pon = (id, ...hijos) => $(id).replaceChildren(...hijos)
const hora = (t, s) => new Date(t * 1000).toLocaleTimeString('es', { hour: '2-digit', minute: '2-digit', ...(s ? { second: '2-digit' } : {}) })
const coma = (n) => n.toLocaleString('es', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
function dia(t) {
  const d = new Date(t * 1000), hoy = new Date(), ayer = new Date()
  ayer.setDate(hoy.getDate() - 1)
  if (d.toDateString() === hoy.toDateString()) return 'Hoy'
  if (d.toDateString() === ayer.toDateString()) return 'Ayer'
  return d.toLocaleDateString('es', { weekday: 'long', day: 'numeric', month: 'long' })
}

async function pide(ruta, opciones) {
  const r = await fetch(API + ruta, opciones)
  if (!r.ok) {
    const detalle = await r.json().catch(() => ({}))
    throw new Error(r.status === 403 ? 'Tu usuario no tiene permiso para ver esto.' : detalle.detail || 'Error ' + r.status)
  }
  return r.json()
}
function avisa(texto) { $('aviso').hidden = !texto; $('aviso').textContent = texto || '' }

function frase(a) {
  if (a.fase === 'sin_conexion') return a.desde ? `desde ${dia(a.desde).toLowerCase()} a las ${hora(a.desde)}` : ''
  if (!a.ultima) return 'Todavía no le han pedido nada'
  if (a.fase === 'speaking' && a.ultima.respuesta) return `«${a.ultima.respuesta}»`
  return `«${a.ultima.texto}», ${dia(a.ultima.inicio).toLowerCase()} a las ${hora(a.ultima.inicio)}`
}
async function pintaAhora() {
  const d = await pide('ahora')
  avisa(d.ha ? '' : 'Home Assistant no contesta: puede que lo que ves no esté al día.')
  $('avanzado').hidden = !d.admin
  $('guarda').textContent = `El audio se borra a los ${d.guarda.audio} días y el texto a los ${d.guarda.texto}. Todo se guarda en la Raspberry.`
  pon('aparatos', ...(d.aparatos.length ? d.aparatos.map((a) => h('div', { class: 'aparato' },
    h('div', { class: 'cristal ' + a.fase }, h('strong', {}, FASES[a.fase] || 'Arrancando…'), h('span', {}, frase(a))),
    h('h3', {}, a.nombre),
    h('p', { class: 's' }, [a.wifi != null && a.fase !== 'sin_conexion' && `Wifi ${a.wifi < -75 ? 'floja' : a.wifi < -65 ? 'normal' : 'buena'} (${a.wifi})`, a.volumen != null && `volumen ${a.volumen} %`].filter(Boolean).join(', ')),
  )) : [h('p', {}, 'No veo ninguna Alexa en Home Assistant.')]))
  pon('mirar', ...(d.mirar.length ? d.mirar.map((m) => h('div', { class: 'fila' },
    h('div', {}, h('h3', {}, m.titulo), h('p', { class: 's' }, m.texto)),
    m.tipo === 'turno' && h('button', { type: 'button', onclick: () => abre(m.id) }, 'Ver qué pasó'),
  )) : [h('p', { class: 'fila' }, 'Nada. Todo va bien.')]))
  pon('dia', ...[['Peticiones', d.dia.peticiones], ['Fallaron', d.dia.mal], ['Se despertó sola', d.dia.sin_querer]]
    .map(([n, v]) => h('div', { class: 'fila' }, h('div', {}, n), h('span', { class: 'num' }, String(v)))))
}

const clase = (t) => 'r' + (t.marcada || t.resultado === 'fallo' || t.resultado === 'sin_respuesta' ? ' mal' : t.resultado === 'nadie' || t.resultado === 'en_curso' ? ' gris' : '')
const titulo = (t) => t.texto ? `«${t.texto}»` : 'Ninguna petición'
function resumen(t) {
  const r = t.resultado === 'bien' && t.tardo != null ? `Contestada en ${coma(t.tardo)} s` : RES[t.resultado]
  return t.marcada ? r + ', y dijiste que estuvo mal' : r
}
function pintaLista() {
  let anterior = ''
  const nodos = []
  for (const t of estado.turnos) {
    if (dia(t.inicio) !== anterior) nodos.push(h('p', { class: 'dia' }, anterior = dia(t.inicio)))
    nodos.push(h('button', { type: 'button', class: 'turno', 'data-id': t.id, 'aria-pressed': String(t.id === estado.id), onclick: () => elige(t.id, true) },
      h('span', { class: 'q' }, titulo(t)),
      h('span', { class: 's' }, [t.aparato, hora(t.inicio), t.quien, !t.llamada && 'seguía escuchando'].filter(Boolean).join(', ')),
      h('span', { class: clase(t) }, resumen(t))))
  }
  const foco = document.activeElement?.dataset?.id
  pon('lista', ...(nodos.length ? nodos : [h('p', {}, $('busca').value || estado.filtro !== 'todo' ? 'Nada con ese filtro.' : 'Aún no hay ninguna petición apuntada.')]))
  if (foco) document.querySelector(`.turno[data-id="${foco}"]`)?.focus()
  $('mas').hidden = !estado.mas
  document.querySelectorAll('[data-filtro]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.filtro === estado.filtro)))
}
let vez = 0
async function carga(modo) {
  const mia = ++vez
  const q = new URLSearchParams({ filtro: estado.filtro, busca: $('busca').value })
  if (modo === 'mas') q.set('antes', estado.turnos.at(-1).id)
  const d = await pide('turnos?' + q)
  if (mia !== vez) return
  if (modo === 'mas') { estado.turnos.push(...d.turnos); estado.mas = d.hay_mas }
  else if (modo === 'refresco') {
    // conserva las páginas viejas ya abiertas
    const ultimo = d.turnos.at(-1)?.id ?? 0
    const viejos = d.hay_mas ? estado.turnos.filter((t) => t.id < ultimo) : []
    if (!viejos.length) estado.mas = d.hay_mas
    estado.turnos = [...d.turnos, ...viejos]
  } else { estado.turnos = d.turnos; estado.mas = d.hay_mas }
  pintaLista()
  if (estado.id == null && estado.turnos.length) await elige(estado.turnos[0].id)
  else if (!estado.turnos.length && modo !== 'refresco') { estado.id = null; pon('detalle') }
}

async function elige(id, tocado) {
  estado.id = id
  estado.firma = ''
  pintaLista()
  await pintaDetalle()
  if (tocado && matchMedia('(max-width: 800px)').matches) { $('detalle').scrollIntoView(); $('detalle').focus({ preventScroll: true }) }
}
async function pintaDetalle() {
  const id = estado.id
  const t = await pide('turnos/' + id)
  // sin cambios no se repinta: cortaría el audio que esté sonando
  const firma = JSON.stringify(t)
  if (id !== estado.id || firma === estado.firma) return
  estado.firma = firma
  const accion = (texto, hacer) => h('button', { type: 'button', onclick: async () => { try { await hacer() } catch (e) { avisa(e.message) } } }, texto)
  pon('detalle',
    h('h2', {}, titulo(t)),
    h('p', { class: 's' }, [t.aparato, `${dia(t.inicio).toLowerCase()} a las ${hora(t.inicio, true)}`, t.quien].filter(Boolean).join(', ')),
    h('p', { class: clase(t), style: 'padding-bottom:12px' }, resumen(t)),
    ...t.pasos.map((p) => h('div', { class: 'paso' + (p.mal ? ' mal' : '') },
      h('span', { class: 't', title: hora(p.hora, true) }, p.t == null ? hora(p.hora) : coma(p.t) + ' s'),
      h('div', { class: 'x' }, p.texto, p.detalle && h('details', {}, h('summary', {}, 'Ver la orden completa'),
        h('pre', {}, `${p.detalle.orden}\n${JSON.stringify(p.detalle.datos, null, 1)}\n\nRespuesta en ${coma(p.detalle.tardo)} s:\n${p.detalle.respuesta}`))))),
    t.respuesta && h('div', { class: 'paso' }, h('span', { class: 't' }, 'Dijo'), h('div', { class: 'x' }, `«${t.respuesta}»`)),
    h('div', { class: 'caja' }, h('h3', {}, 'En una frase'), h('p', {}, t.por_que)),
    t.previo && h('p', { class: 's' }, 'Lo que la despertó'),
    t.previo && h('audio', { controls: '', preload: 'none', src: `${API}turnos/${id}/previo`, 'aria-label': 'Lo que la despertó' }),
    t.previo && t.audio && h('p', { class: 's' }, 'Lo que oyó después'),
    t.audio && h('audio', { controls: '', preload: 'none', src: `${API}turnos/${id}/audio`, 'aria-label': 'Lo que oyó' }),
    h('div', { class: 'botones' },
      accion(t.marcada ? 'Quitar la marca' : 'Esto estuvo mal', async () => {
        await pide(`turnos/${id}/marca`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mal: !t.marcada }) })
        await Promise.all([carga('refresco'), pintaDetalle()])
      }),
      borrar(id, accion)),
  )
}
function borrar(id, accion) {
  // dos toques en vez de una ventana de confirmación
  const caja = h('span', {})
  const primero = accion('Borrar', async () => caja.replaceChildren(accion('Sí, borrar texto y audio', async () => {
    await pide('turnos/' + id, { method: 'DELETE' })
    estado.id = null
    await carga()
  })))
  caja.append(primero)
  return caja
}

function ve(ir) {
  estado.ir = ir
  for (const s of ['ahora', 'conversaciones']) $(s).hidden = s !== ir
  document.querySelectorAll('[data-ir]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.ir === ir)))
  return refresca(true)
}
function abre(id) {
  estado.filtro = 'todo'; $('busca').value = ''; estado.id = id; estado.firma = ''
  ve('conversaciones').then(pintaDetalle).catch((e) => avisa(e.message))
}
async function refresca(entrando) {
  try {
    if (estado.ir === 'ahora') await pintaAhora()
    else {
      await carga(entrando ? '' : 'refresco')
      if (!entrando && estado.id != null) await pintaDetalle()
      avisa('')
    }
  } catch (e) { avisa(e instanceof TypeError ? 'No llego al programa de las Alexas. Lo sigo intentando.' : e.message) }
}
const prueba = (f) => f().catch((e) => avisa(e.message))
document.querySelectorAll('[data-ir]').forEach((b) => b.addEventListener('click', () => ve(b.dataset.ir)))
document.querySelectorAll('[data-filtro]').forEach((b) => b.addEventListener('click', () => { estado.filtro = b.dataset.filtro; estado.id = null; prueba(() => carga()) }))
$('mas').addEventListener('click', () => prueba(() => carga('mas')))
let espera
$('busca').addEventListener('input', () => { clearTimeout(espera); espera = setTimeout(() => { estado.id = null; prueba(() => carga()) }, 300) })
async function late() {
  if (!document.hidden) await refresca(false)
  setTimeout(late, estado.ir === 'ahora' ? 2500 : 6000)
}
prueba(pintaAhora) // el pie y el enlace de administrador, aunque se cambie de pestaña enseguida
ve('ahora').then(() => setTimeout(late, 2500))
