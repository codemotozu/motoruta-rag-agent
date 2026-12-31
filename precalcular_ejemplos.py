# Calcula, con el mismo modelo y temperatura 0, las respuestas de los ejemplos de la página y las guarda en
# respuestas_ejemplos_<idioma>.json. Uso: python precalcular_ejemplos.py de en
import json
import sys
import uuid

import app

for codigo in sys.argv[1:] or app.IDIOMAS:
    salida = {}
    for mensaje in app.IDIOMAS[codigo].EJEMPLOS:
        servicio = app.ServicioRuta("precalculo", codigo)    # servicio sin caché ni ejemplos guardados
        eventos = list(servicio.atender(mensaje, f"precalculo-{uuid.uuid4().hex[:8]}", 0.0, False))
        fin = eventos[-1]
        if fin["error"]:
            sys.exit(f"Falló «{mensaje}»: {fin['error']}")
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
        print(f"{codigo} | {fin['total (s)']:6.1f} s | {fin['ruta']:10} | {fin['herramientas']:18} | {app.recortar(fin['respuesta'], 90)}")
    with open(app.archivo_precalculadas(codigo), "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=1)
    print(f"{len(salida)} ejemplos guardados en {app.archivo_precalculadas(codigo)}")
