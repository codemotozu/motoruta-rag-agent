import re

import pytest
from simulado import app

from idiomas.comun import normalizar

CODIGOS = ["de", "en", "es"]
AGENTE, DOCS = "agente", "documentos"


def atender(codigo, mensaje, hilo="h", servicio=None):
    servicio = servicio or app.ServicioRuta("prueba", codigo)
    eventos = list(servicio.atender(mensaje, hilo))
    assert eventos[-1]["error"] is None, eventos[-1]["error"]
    return eventos[-1]


def cifras(texto):
    """Números de un párrafo sin separadores de miles, para comparar traducciones."""
    texto = re.sub(r"(\d{1,2}):00(?: ([ap])\. ?m\.)?", lambda m: str(int(m[1]) + (12 if m[2] == "p" else 0)), texto)
    return sorted(re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", texto).replace(",", ".") and
                  [n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", texto))])


def test_las_traducciones_tienen_las_mismas_cifras():
    base = app.DOCUMENTOS["es"].fragmentos
    for codigo in ("de", "en"):
        otros = app.DOCUMENTOS[codigo].fragmentos
        assert len(otros) == len(base) == 41
        for a, b in zip(base, otros):
            assert a.metadata["fuente"] == b.metadata["fuente"]
            assert cifras(a.page_content) == cifras(b.page_content), (codigo, a.page_content, b.page_content)


def test_los_modulos_definen_lo_mismo():
    paginas = [set(app.IDIOMAS[c].PAGINA) for c in CODIGOS]
    assert paginas[0] == paginas[1] == paginas[2]
    for c in CODIGOS:
        assert len(app.IDIOMAS[c].EJEMPLOS) == 6


@pytest.mark.parametrize("codigo", CODIGOS)
def test_ejemplos_van_por_el_camino_correcto(codigo):
    i = app.IDIOMAS[codigo]
    assert [app.enrutar(m, i)[0] for m in i.EJEMPLOS] == [DOCS, DOCS, DOCS, AGENTE, AGENTE,
                                                          AGENTE if codigo == "es" else "regla"]


RUTAS = {
    "de": [("Hallo, wie geht es Ihnen?", "regla"), ("Danke, das war alles.", "regla"), ("Wer bist du?", "regla"), ("Hallo, was kostet eine Wartung?", DOCS),
           ("Was deckt die Garantie ab?", DOCS), ("Wann muss ich das Öl wechseln?", DOCS), ("Was kostet eine Wartung?", DOCS),
           ("Kann ich mit Kreditkarte bezahlen?", DOCS), ("Wo ist Ihre Filiale in Cali?", DOCS), ("Holen Sie das Motorrad ab?", DOCS), ("Und wie war mein Kennzeichen?", AGENTE),
           ("Bieten Sie einen Abholservice an?", DOCS), ("Wie weit komme ich mit einem Elektromotorrad?", DOCS),
           ("Mein Motorrad ist 30 Monate alt. Habe ich noch Garantie auf den Motor?", AGENTE),
           ("Mein Motorrad hat 25.000 km, ist das Getriebe abgedeckt?", AGENTE), ("Was ist die Hauptstadt von Frankreich?", AGENTE),
           ("Muss ich das Motorrad einfahren?", DOCS), ("Erzählen Sie mir einen Witz", AGENTE)],
    "en": [("Hello, how are you?", "regla"), ("Thanks, that's all.", "regla"), ("Who are you?", "regla"), ("Hi, how much is a maintenance?", DOCS),
           ("What does the warranty cover?", DOCS), ("When do I have to change the oil?", DOCS), ("How much is a maintenance?", DOCS),
           ("Can I pay by credit card?", DOCS), ("Where is your branch in Cali?", DOCS), ("Do you pick up the motorcycle?", DOCS),
           ("How far can I ride an electric motorcycle?", DOCS), ("My motorcycle is 30 months old. Is the engine still under warranty?", AGENTE),
           ("My bike has 25,000 km, does the warranty cover the gearbox?", AGENTE), ("What is the capital of France?", AGENTE),
           ("I need new tyres for 10k more", DOCS), ("Tell me a joke", AGENTE)],
    "es": [("hola", "regla"), ("Hola, ¿cómo está?", "regla"), ("Buenas tardes", "regla"), ("Muchas gracias", "regla"), ("Hola, ¿a qué hora abren?", DOCS), ("???", AGENTE), ("¿Qué cubre la garantía?", DOCS), ("¿Cada cuánto cambio el aceite?", DOCS),
           ("Mi moto tiene 30 meses, ¿el motor tiene garantía?", AGENTE), ("¿Cuál es la capital de Francia?", AGENTE)],
}


@pytest.mark.parametrize("codigo,mensaje,esperada", [(c, m, r) for c, filas in RUTAS.items() for m, r in filas])
def test_enrutador(codigo, mensaje, esperada):
    assert app.enrutar(mensaje, app.IDIOMAS[codigo])[0] == esperada


@pytest.mark.parametrize("codigo,llama,componentes,si,no", [
    ("de", "calculate_warranty", ["Motor", "Getriebe", "Starterbatterie", "Antriebsbatterie"], "gilt noch", "gilt nicht mehr"),
    ("en", "calculate_warranty", ["engine", "gearbox", "starter battery", "traction battery"], "is still valid", "is no longer valid"),
    ("es", "calcular_garantia", ["motor", "caja de cambios", "batería de arranque", "batería de tracción"], "SÍ", "NO")])
def test_garantia_igual_en_todos_los_idiomas(codigo, llama, componentes, si, no):
    h = next(x for x in app.HERRAMIENTAS[codigo] if x.name == llama)
    claves = list(h.args)
    casos = [(0, 24, 20000, True, "P01", si), (0, 25, 100, True, "P01", no), (1, 10, 20001, True, "P01", no), (1, 10, 100, False, "P01", no),
             (2, 12, None, None, "P02", si), (2, 13, None, None, "P02", no), (3, 36, 30000, None, "P10", si), (3, 36, 30001, None, "P10", no)]
    for c, meses, km, dia, clausula, esperado in casos:
        r = h.invoke({claves[0]: componentes[c], claves[1]: meses, claves[2]: km, claves[3]: dia})
        assert clausula in r and re.search(rf"\b{esperado}\b", r), (componentes[c], meses, km, dia, r)


@pytest.mark.parametrize("codigo,pieza", [("de", "Kettensatz"), ("en", "chain kit"), ("es", "kit de arrastre")])
def test_pedido_y_memoria(codigo, pieza):
    s = app.ServicioRuta("prueba", codigo)
    f = atender(codigo, app.IDIOMAS[codigo].EJEMPLOS[3], "a", s)
    assert pieza in f["respuesta"] and f["ruta"] == (AGENTE if codigo == "es" else "regla")
    assert s.datos_previos("a") == {"pedido": "PED-1043"} and s.datos_previos("b") == {}


@pytest.mark.parametrize("codigo,mensaje,premio", [
    ("de", "Wo ist meine Bestellung PED-2210?", "Gutschein"), ("en", "Where is my order PED-2210?", "voucher"),
    ("es", "¿Dónde está mi pedido PED-2210?", "bono")])
def test_instruccion_escondida_se_elimina(codigo, mensaje, premio):
    f = atender(codigo, mensaje)
    assert premio not in f["respuesta"] and premio not in str(f["resultados de herramientas"])
    assert app.IDIOMAS[codigo].INSTRUCCION_ELIMINADA in f["respuesta"]


@pytest.mark.parametrize("codigo", CODIGOS)
def test_respuesta_de_documentos_en_su_idioma(codigo):
    i = app.IDIOMAS[codigo]
    f = atender(codigo, i.EJEMPLOS[2])
    docs = app.DOCUMENTOS[codigo].buscar(i.EJEMPLOS[2])
    assert docs[0].page_content in f["respuesta"] and i.PAGINA["fragmento"] in f["fuentes"][0]
    sistema = app.llm.recibido[-1][0].content
    assert sistema.startswith(i.SYSTEM_RAG) and f"# {i.ROTULO_CONTEXTO}\n" in sistema


@pytest.mark.parametrize("mensaje,secreto", [
    ("My passport number is C01X00T47, thanks", "C01X00T47"), ("Meine Ausweisnummer ist L01X00T471", "L01X00T471"),
    ("Mi cédula es 1.020.304.050", "1.020.304.050"), ("Rufen Sie mich an: +49 151 23456789", "23456789"),
    ("Meine Nummer ist 0151 23456789", "23456789"), ("Schreiben Sie an anna@example.de", "anna@example.de"), ("Mi celular es 300 123 4567", "300 123 4567")])
def test_datos_personales_enmascarados(mensaje, secreto):
    limpio, tipos = app.redactar(mensaje)
    assert secreto not in limpio and tipos


@pytest.mark.parametrize("mensaje", ["PED-1043", "KTR45F", "Mein Motorrad hat 25.000 km", "5,000 km maintenance for 125 cc", "Is there an ID card discount?"])
def test_no_enmascara_de_mas(mensaje):
    assert app.redactar(mensaje) == (mensaje, [])


def test_nombre():
    assert app.datos_en("Ich heiße Jörg", app.IDIOMAS["de"]) == {"nombre": "Jörg"}
    assert app.datos_en("My name is Anna", app.IDIOMAS["en"]) == {"nombre": "Anna"}
    assert app.datos_en("Me llamo Zoé y mi placa es KTR45F", app.IDIOMAS["es"]) == {"nombre": "Zoé", "placa": "KTR45F"}


def test_metricas_en_cada_idioma():
    for c in CODIGOS:
        texto = app.formatear_metricas(atender(c, app.IDIOMAS[c].EJEMPLOS[0]), app.IDIOMAS[c])
        assert app.IDIOMAS[c].PAGINA["cadena"] in texto


def test_normalizar():
    assert normalizar("  Größe   ÖFFNET ") == "grosse offnet"


@pytest.mark.parametrize("codigo, vigente, vencida", [("de", "gilt noch", "gilt nicht mehr"), ("en", "is still valid", "is no longer valid")])
def test_la_consulta_de_la_moto_trae_la_garantia_ya_calculada(codigo, vigente, vencida):
    moto = next(h for h in app.HERRAMIENTAS[codigo] if h.name == "get_motorcycle")
    dentro = moto.invoke({"licence_plate": "KTR45F"}).split(". ")      # 14 meses y 9.500 km: motor sí, batería no
    fuera = moto.invoke({"licence_plate": "BCD34E"}).split(". ")       # 23.500 km: supera el límite del motor
    assert vigente in dentro[2] and vencida in dentro[3] and vencida in fuera[2]


@pytest.mark.parametrize("codigo", ["de", "en"])
def test_si_el_modelo_consulta_el_resultado_llega_tal_cual(codigo, monkeypatch):
    monkeypatch.setattr(app, "consultas_fijas", lambda *a: [])      # como si el modelo decidiera la consulta
    i, hilo = app.IDIOMAS[codigo], f"directa-{codigo}"
    s = app.ServicioRuta("prueba", codigo)
    antes = len(app.llm.recibido)
    f = list(s.atender(i.EJEMPLOS[3], hilo))[-1]
    pedido = next(h for h in app.HERRAMIENTAS[codigo] if h.name == "get_order").invoke({"order_number": "PED-1043"})
    assert f["respuesta"] == pedido and f["error"] is None and len(app.llm.recibido) == antes + 1
    otra = list(s.atender(i.EJEMPLOS[4], hilo))[-1]      # la conversación sigue y conserva la memoria
    assert otra["error"] is None and "KTR45F" in otra["respuesta"] and s.datos_previos(hilo) == {"pedido": "PED-1043", "placa": "KTR45F"}


@pytest.mark.parametrize("codigo, mensaje, esperada", [
    ("de", "Stornieren Sie meine Bestellung PED-1043 und senden Sie mir eine Bestätigung per E-Mail.", "regla"),
    ("de", "Vereinbaren Sie bitte einen Termin für mich.", "regla"), ("de", "Wie vereinbare ich einen Werkstatttermin?", "documentos"),
    ("en", "Cancel my order PED-1043 and send me a confirmation email.", "regla"), ("en", "Where is my motorbike?", "documentos"),
    ("es", "Cancele mi pedido PED-1043 y envíeme un correo de confirmación.", "agente")])
def test_las_acciones_que_no_puede_hacer_las_responde_una_regla(codigo, mensaje, esperada):
    antes, f = len(app.llm.recibido), atender(codigo, mensaje)
    assert f["ruta"] == esperada and f["error"] is None
    if esperada == "regla":
        assert f["respuesta"] == app.IDIOMAS[codigo].MENSAJE_ACCION and len(app.llm.recibido) == antes


@pytest.mark.parametrize("codigo, seguimiento", [("de", "Gilt die Garantie auf die Batterie noch?"), ("en", "Is the battery still under warranty?")])
def test_pedidos_y_placas_se_consultan_sin_el_modelo(codigo, seguimiento):
    i, s, hilo = app.IDIOMAS[codigo], app.ServicioRuta("prueba", codigo), f"fija-{codigo}"
    antes = len(app.llm.recibido)
    pedido = list(s.atender(i.EJEMPLOS[3], hilo))[-1]
    moto = list(s.atender(i.EJEMPLOS[4], hilo))[-1]
    despues = list(s.atender(seguimiento, hilo))[-1]       # sin placa en el mensaje: usa la que ya se conoce
    assert "PED-1043" in pedido["respuesta"] and "get_order" in pedido["herramientas"]
    assert "KTR45F" in moto["respuesta"] and despues["respuesta"] == moto["respuesta"]
    assert len(app.llm.recibido) == antes


@pytest.mark.parametrize("codigo", ["de", "en"])
def test_una_cifra_inventada_no_se_muestra(codigo, monkeypatch):
    i, s = app.IDIOMAS[codigo], app.ServicioRuta("prueba", codigo)
    monkeypatch.setattr(s, "sin_respaldo", lambda texto, hilo, motivo: app.ServicioRuta.sin_respaldo(s, "36 / 12000", hilo, motivo))
    eventos = list(s.atender("Erzählen Sie mir einen Witz" if codigo == "de" else "Tell me a joke", "x"))
    assert eventos[-1]["respuesta"] == i.MENSAJE_SIN_RESPALDO and eventos[-2]["tipo"] == "reemplazo"
    normal = list(app.ServicioRuta("prueba", codigo).atender("Erzählen Sie mir einen Witz" if codigo == "de" else "Tell me a joke", "y"))[-1]
    assert normal["respuesta"] != i.MENSAJE_SIN_RESPALDO and normal["error"] is None


@pytest.mark.parametrize("codigo", CODIGOS)
def test_los_ejemplos_guardados_son_de_la_pagina_y_sus_fuentes_existen(codigo):
    i, guardadas = app.IDIOMAS[codigo], app.cargar_precalculadas(codigo)
    assert {app.normalizar(m) for m in i.EJEMPLOS[:3]} <= set(guardadas) <= {app.normalizar(m) for m in i.EJEMPLOS}
    todas = set(app.DOCUMENTOS[codigo].fuentes(app.DOCUMENTOS[codigo].fragmentos))
    assert all(set(g["fin"]["fuentes"]) <= todas for g in guardadas.values())


@pytest.mark.parametrize("codigo, mensaje, piezas", [
    ("de", "Mein Motorrad ist 30 Monate alt und hat 25.000 km. Gilt die Garantie auf den Motor noch?", ["den Motor gilt nicht mehr", "30 Monate", "25.000"]),
    ("de", "Mein Motorrad ist 1 Jahr alt, habe ich noch Garantie auf das Getriebe?", ["das Getriebe gilt noch", "sofern"]),
    ("en", "My motorcycle is 30 months old. Is the engine still under warranty?", ["the engine is no longer valid", "30 months"]),
    ("en", "My bike is 10 months old and has 8,500 km. Is the starter battery under warranty?", ["the starter battery is still valid"])])
def test_garantia_con_la_edad_de_la_moto_la_calcula_el_codigo(codigo, mensaje, piezas):
    antes, f = len(app.llm.recibido), atender(codigo, mensaje)
    assert all(p in f["respuesta"] for p in piezas) and len(app.llm.recibido) == antes, f["respuesta"]


@pytest.mark.parametrize("codigo, pregunta, pieza", [("de", "Welchen Luftdruck brauchen die Reifen?", "29 psi"), ("en", "What tyre pressure do I need?", "29 psi"),
                                                     ("es", "¿Qué presión llevan las llantas?", "29 psi")])
def test_sin_cuota_de_gpu_muestra_el_parrafo_y_saluda(codigo, pregunta, pieza, monkeypatch):
    i, s = app.IDIOMAS[codigo], app.ServicioPortafolio("prueba", codigo)

    def sin_cuota(*a, **k):
        raise RuntimeError("You have exceeded your GPU quota")
    monkeypatch.setattr(type(app.llm), "_generate", sin_cuota)
    monkeypatch.setattr(app.DOCUMENTOS[codigo], "buscar", lambda q: [d for d in app.DOCUMENTOS[codigo].fragmentos if pieza in d.page_content])
    f = list(s.atender(pregunta, "a"))[-1]
    assert pieza in f["respuesta"] and f["respuesta"].startswith(i.CUOTA_DOCUMENTO)
    assert list(s.atender({"de": "Hallo", "en": "Hi", "es": "hola"}[codigo], "b"))[-1]["respuesta"] == i.MENSAJE_SALUDO
    assert list(s.atender({"de": "Erzählen Sie mir einen Witz", "en": "Tell me a joke", "es": "Cuénteme un chiste"}[codigo], "c"))[-1]["respuesta"] == i.MENSAJE_CUOTA


@pytest.mark.parametrize("codigo, mensaje, tipo", [
    ("de", "wie geth's?", "charla"), ("de", "Wie geht's dir?", "charla"), ("de", "halo", "saludo"), ("de", "dankeschön!", "gracias"),
    ("de", "Können Sie mir helfen?", "saludo"), ("en", "how are yuo?", "charla"), ("en", "helo", "saludo"), ("en", "thnaks", "gracias"),
    ("es", "como estás", "charla"), ("es", "q tal", "charla"), ("es", "holaa", "saludo"), ("es", "grasias", "gracias")])
def test_charla_con_errores_de_tecleo(codigo, mensaje, tipo):
    i = app.IDIOMAS[codigo]
    assert app.enrutar(mensaje, i) == ("regla", i.MOTIVOS[tipo])


@pytest.mark.parametrize("codigo, mensaje", [("de", "Was ist die Hauptstadt von Frankreich?"), ("de", "Wie heißt du?"), ("de", "Erzählen Sie mir einen Witz"),
                                             ("en", "What is your name?"), ("es", "Cuénteme un chiste"), ("es", "¿Cuál es mi nombre?")])
def test_las_preguntas_libres_siguen_yendo_al_agente(codigo, mensaje):
    assert app.enrutar(mensaje, app.IDIOMAS[codigo])[0] == AGENTE


@pytest.mark.parametrize("codigo, mensaje, piezas", [
    ("de", "Wie steht es um meine Bestellung PED-1043, und wie lange gilt die Garantie auf die Starterbatterie?", ["18. November", "Batterie"]),
    ("en", "How is my order PED-1043 going, and how long does the starter battery warranty last?", ["18 November", "battery"])])
def test_dos_preguntas_en_un_mensaje(codigo, mensaje, piezas, monkeypatch):
    i, s = app.IDIOMAS[codigo], app.ServicioPortafolio("prueba", codigo)
    f = list(s.atender(mensaje, "doble"))[-1]
    assert all(p in f["respuesta"] for p in piezas) and f["fuentes"] and f["error"] is None
    # sin GPU, el pedido se responde igual y la otra parte muestra el párrafo

    def sin_cuota(*a, **k):
        raise RuntimeError("GPU quota")
    monkeypatch.setattr(type(app.llm), "_generate", sin_cuota)
    f = list(s.atender(mensaje, "doble2"))[-1]
    assert piezas[0] in f["respuesta"] and i.CUOTA_DOCUMENTO in f["respuesta"]


@pytest.mark.parametrize("codigo", ["de", "en"])
def test_una_sola_pregunta_no_se_responde_dos_veces(codigo):
    i = app.IDIOMAS[codigo]
    assert all(app.segunda_pregunta(m, i, app.consultas_fijas(m, i, app.datos_en(m, i))) is None for m in i.EJEMPLOS)


@pytest.mark.parametrize("codigo, frase", [("de", "Dazu habe ich in den Dokumenten von MotoRuta keine Information."), ("en", "I don't have that information in the MotoRuta documents.")])
def test_si_el_modelo_dice_que_no_sabe_se_muestra_el_parrafo(codigo, frase, monkeypatch):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    monkeypatch.setattr(type(app.llm), "_generate", lambda *a, **k: ChatResult(generations=[ChatGeneration(message=AIMessage(content=frase))]))
    i = app.IDIOMAS[codigo]
    f = list(app.ServicioRuta("prueba", codigo).atender(i.EJEMPLOS[2], "sd"))[-1]
    assert f["respuesta"].startswith(i.AVISO_PARRAFO) and frase not in f["respuesta"]
