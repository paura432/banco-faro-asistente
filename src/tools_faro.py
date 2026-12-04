"""Tools del agente de Banco Faro: funciones normales de Python, sin ningún modelo.

Los datos de banco.json se cargan una sola vez en memoria: los pagos cambian los datos
mientras corre el programa, no el archivo. Ninguna tool recibe el cliente como argumento.
"""

import copy
import json
from datetime import date, datetime
from pathlib import Path

import rag

RUTA_BANCO = Path(__file__).resolve().parent.parent / "data" / "raw" / "banco.json"
CLIENTE_ACTUAL = "CL-104"

_ORIGINAL = json.loads(RUTA_BANCO.read_text(encoding="utf-8"))
BANCO = copy.deepcopy(_ORIGINAL)
PAGOS = {}  # (codigo, numero) -> pago hecho en esta sesión


def recargar():
    """Vuelve a los datos de banco.json, sin pagos hechos (para empezar de cero)."""
    global BANCO
    BANCO = copy.deepcopy(_ORIGINAL)
    PAGOS.clear()


def _error(codigo, mensaje):
    return {"error": codigo, "mensaje": mensaje}


def _prestamo(codigo):
    """El préstamo solo si es del cliente actual; si es de otro, como si no existiera."""
    for p in BANCO["prestamos"]:
        if p["codigo"] == codigo and p["cliente"] == CLIENTE_ACTUAL:
            return p
    return None


def _cuenta(iban):
    return next(c for c in BANCO["cuentas"] if c["iban"] == iban)


def _fecha_cuota(prestamo, numero):
    primera = date.fromisoformat(prestamo["primer_vencimiento"])
    meses = primera.month - 1 + numero - 1
    return date(primera.year + meses // 12, meses % 12 + 1, prestamo["dia_cobro"]).isoformat()


def buscar_en_documentos(pregunta):
    """Busca en los documentos oficiales de Banco Faro (condiciones, comisiones, normas,
    horarios, procedimientos). Úsala para cualquier pregunta sobre cómo funciona el banco.
    Devuelve fragmentos con su fuente y sección, que hay que citar en la respuesta.
    Si la lista viene vacía, los documentos no tienen esa información: no la inventes."""
    fragmentos = [{"fuente": f["fuente"], "seccion": f["seccion"], "texto": f["texto"]}
                  for f in rag.buscar(pregunta)]
    if not fragmentos:
        return {"fragmentos": [], "aviso": "Ningún documento responde a esta pregunta."}
    return {"fragmentos": fragmentos}


def consultar_prestamo(codigo):
    """Consulta un préstamo del cliente que ha iniciado sesión, por su código (p. ej. "P-2041").
    Devuelve la cuota mensual, las cuotas pagadas y pendientes, el estado, la cuenta de cargo
    y la próxima cuota pendiente con su número y su fecha.
    Error posible: no_encontrado (no existe o no es de este cliente)."""
    p = _prestamo(codigo)
    if p is None:
        return _error("no_encontrado", f"No hay ningún préstamo {codigo} a nombre del cliente.")
    pendientes = p["plazo_meses"] - p["cuotas_pagadas"]
    proxima = None
    if pendientes > 0 and p["estado"] == "activo":
        numero = p["cuotas_pagadas"] + 1
        proxima = {"numero": numero, "fecha": _fecha_cuota(p, numero), "importe": p["cuota"]}
    return {
        "codigo": p["codigo"], "tipo": p["tipo"], "importe": p["importe"], "tin": p["tin"],
        "cuota": p["cuota"], "plazo_meses": p["plazo_meses"],
        "cuotas_pagadas": p["cuotas_pagadas"], "cuotas_pendientes": pendientes,
        "estado": p["estado"], "cuenta_cargo": p["cuenta_cargo"], "proxima_cuota": proxima,
    }


def _cobrar(codigo, numero, idempotente):
    p = _prestamo(codigo)
    if p is None:
        return _error("no_encontrado", f"No hay ningún préstamo {codigo} a nombre del cliente.")
    if not isinstance(numero, int) or not 1 <= numero <= p["plazo_meses"]:
        return _error("cuota_inexistente", f"El préstamo {codigo} no tiene una cuota número {numero}.")
    if idempotente and numero <= p["cuotas_pagadas"]:
        if (codigo, numero) in PAGOS:
            return {**PAGOS[(codigo, numero)], "ya_pagada": True}
        return {"codigo": codigo, "numero": numero, "ya_pagada": True,
                "mensaje": "Esta cuota ya estaba pagada; no se ha cobrado nada."}
    if p["estado"] != "activo" or numero != p["cuotas_pagadas"] + 1:
        # PROVISIONAL: nombre de este cuarto error (el enunciado nombra tres).
        return _error("cuota_no_permitida",
                      f"Solo se puede pagar la próxima cuota pendiente del préstamo {codigo} "
                      f"(la número {p['cuotas_pagadas'] + 1}).")
    cuenta = _cuenta(p["cuenta_cargo"])
    if cuenta["saldo"] < p["cuota"]:
        return _error("saldo_insuficiente",
                      f"La cuenta de cargo {cuenta['iban']} tiene {cuenta['saldo']:.2f} € "
                      f"y la cuota es de {p['cuota']:.2f} €.")
    cuenta["saldo"] = round(cuenta["saldo"] - p["cuota"], 2)
    p["cuotas_pagadas"] += 1
    if p["cuotas_pagadas"] == p["plazo_meses"]:
        p["estado"] = "liquidado"
    pago = {"codigo": codigo, "numero": numero, "importe": p["cuota"],
            "cuenta_cargo": cuenta["iban"], "saldo_cuenta_tras_pago": cuenta["saldo"],
            "fecha_pago": datetime.now().isoformat(timespec="seconds"), "ya_pagada": False}
    PAGOS[(codigo, numero)] = pago
    return pago


def pagar_cuota(codigo, numero):
    """Paga por adelantado una cuota de un préstamo del cliente con el saldo de su cuenta de cargo.
    Solo se puede pagar la próxima cuota pendiente (consulta antes el préstamo para saber su número).
    Úsala SOLO si el cliente ha confirmado explícitamente el pago.
    Devuelve el pago y el saldo que queda en la cuenta de cargo (saldo_cuenta_tras_pago). Si la cuota ya estaba pagada, devuelve el mismo pago
    con ya_pagada=true y no cobra otra vez.
    Errores posibles: no_encontrado, cuota_inexistente, cuota_no_permitida, saldo_insuficiente."""
    return _cobrar(codigo, numero, idempotente=True)


def pagar_cuota_sin_idempotencia(codigo, numero):
    """Primera versión de pagar_cuota, antes de hacerla idempotente (sección 10)."""
    return _cobrar(codigo, numero, idempotente=False)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "buscar_en_documentos",
            "description": "Busca en los documentos oficiales de Banco Faro (condiciones, comisiones, "
                           "normas, horarios, procedimientos). Devuelve fragmentos con fuente y sección "
                           "para citar. Lista vacía = los documentos no lo dicen.",
            "parameters": {
                "type": "object",
                "properties": {"pregunta": {"type": "string", "description": "La duda del cliente, en una frase."}},
                "required": ["pregunta"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "consultar_prestamo",
            "description": "Consulta un préstamo del cliente: cuota, cuotas pagadas y pendientes, estado y "
                           "próxima cuota (número y fecha). Error: no_encontrado.",
            "parameters": {
                "type": "object",
                "properties": {"codigo": {"type": "string", "description": "Código del préstamo, p. ej. P-2041."}},
                "required": ["codigo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pagar_cuota",
            "description": "Paga la próxima cuota pendiente de un préstamo del cliente con su cuenta de cargo. "
                           "Solo con confirmación explícita del cliente. Errores: no_encontrado, "
                           "cuota_inexistente, cuota_no_permitida, saldo_insuficiente.",
            "parameters": {
                "type": "object",
                "properties": {
                    "codigo": {"type": "string", "description": "Código del préstamo, p. ej. P-2041."},
                    "numero": {"type": "integer", "description": "Número de la cuota (la próxima pendiente)."},
                },
                "required": ["codigo", "numero"],
            },
        },
    },
]

REGISTRO = {
    "buscar_en_documentos": buscar_en_documentos,
    "consultar_prestamo": consultar_prestamo,
    "pagar_cuota": pagar_cuota,
}
