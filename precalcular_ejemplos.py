# Calcula, con el mismo modelo y temperatura 0, las respuestas de los ejemplos de la página y las guarda en
# respuestas_ejemplos.json. Se ejecuta una vez en un computador (python precalcular_ejemplos.py) antes de subir el Space.
import json
import uuid

import app

salida = {}
for mensaje in app.EJEMPLOS:
    servicio = app.ServicioRuta("precalculo")            # servicio sin caché ni ejemplos guardados
    eventos = list(servicio.atender(mensaje, f"precalculo-{uuid.uuid4().hex[:8]}", 0.0, False))
    fin = eventos[-1]
    guardados = [e for e in eventos if e["tipo"] == "herramienta"]
    guardados.append({"tipo": "texto", "delta": fin["respuesta"]})
    guardados += [e for e in eventos if e["tipo"] == "fuentes"]
    salida[mensaje] = {
        "eventos": guardados,
        "respuesta": fin["respuesta"],
        "fin": {k: fin[k] for k in ("servicio", "ruta", "motivo", "herramientas", "argumentos", "datos enmascarados",
                                    "salida bloqueada", "temperatura", "mensaje", "respuesta", "fuentes")},
        "segundos en el computador de origen": round(fin["total (s)"], 1),
    }
    print(f"{fin['total (s)']:6.1f} s | {fin['ruta']:10} | {fin['herramientas']:18} | {app.recortar(fin['respuesta'], 90)}")

with open(app.ARCHIVO_PRECALCULADAS, "w", encoding="utf-8") as f:
    json.dump(salida, f, ensure_ascii=False, indent=1)
print(f"{len(salida)} ejemplos guardados en {app.ARCHIVO_PRECALCULADAS}")
