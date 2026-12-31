"""Ruta · asistente virtual de postventa de MotoRuta (empresa ficticia).

Aplicación Gradio + LangChain: enrutador, cadena RAG, agente con herramientas de solo lectura, memoria por sesión
y middleware de seguridad, en alemán, inglés y español, sobre un LLM local (Qwen3) que corre en CPU o en ZeroGPU.

Cómo ejecutarla:
  * Hugging Face Spaces: se ejecuta sola (`python app.py`).
  * En un computador:   python app.py                  -> http://127.0.0.1:7860
  * Enlace público temporal (Gradio, hasta 1 semana, mientras el equipo esté encendido), en PowerShell:
        $env:RUTA_COMPARTIR="1"; $env:RUTA_USUARIO="demo"; $env:RUTA_CLAVE="una-clave"; python app.py
Variables opcionales: RUTA_MODELO (por defecto Qwen/Qwen3-1.7B), RUTA_MODELO_DE_EN (con GPU, Qwen/Qwen3-4B) y RUTA_HILOS (hilos de CPU para torch).
"""
import warnings
warnings.filterwarnings("ignore")  # va primero: silencia avisos de librerías durante su importación

import os
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
os.environ.setdefault("MIMALLOC_RESET_DELAY", "0")

try:                 # ZeroGPU de Hugging Face: presta una GPU solo mientras se genera (debe importarse antes que torch)
    import spaces
except ImportError:
    spaces = None
ZERO_GPU = spaces is not None and os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "true")

import difflib
import hashlib
import json
import re
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any

import gradio as gr
import torch
import transformers
from gradio import ChatMessage
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, set_seed

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, PIIMiddleware, dynamic_prompt, wrap_tool_call
from langgraph.checkpoint.memory import InMemorySaver

from idiomas import IDIOMAS
from idiomas.comun import normalizar, solo_alfanumerico

transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()

EN_SPACE = bool(os.environ.get("SPACE_ID"))          # Hugging Face define SPACE_ID dentro de un Space
if os.environ.get("RUTA_HILOS") or (EN_SPACE and not ZERO_GPU):   # el plan CPU Basic de Spaces tiene 2 CPU
    torch.set_num_threads(int(os.environ.get("RUTA_HILOS", "2")))
SEMILLA = 42
DISPOSITIVO = os.environ.get("RUTA_DISPOSITIVO") or ("cuda" if ZERO_GPU or torch.cuda.is_available() else "cpu")
PRECISION = torch.bfloat16 if DISPOSITIVO == "cuda" else torch.float32
# Con ZeroGPU la GPU solo existe dentro de las funciones @spaces.GPU; los embeddings (pequeños) se calculan en CPU.
DISPOSITIVO_EMBEDDINGS = "cpu" if ZERO_GPU else DISPOSITIVO
ARG_PRECISION = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
set_seed(SEMILLA)


# --- Utilidades (sección 3.4 del notebook) ------------------------------------------------------------------------
@contextmanager
def cronometro():
    t = {"s": 0.0}
    inicio = time.perf_counter()
    yield t
    t["s"] = time.perf_counter() - inicio


def recortar(texto, n=95):
    t = re.sub(r"\s+", " ", str(texto)).strip()
    return t if len(t) <= n else t[: n - 1] + "…"


def anonimo(texto):
    """Identificador irreversible de una sesión para el registro."""
    return hashlib.sha256(str(texto).encode()).hexdigest()[:10]


# --- Modelo (sección 3.5) -------------------------------------------------------------------------------------------
MODELO = os.environ.get("RUTA_MODELO", "Qwen/Qwen3-1.7B")
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-small"
with cronometro() as t:
    # El español usa el modelo con el que se evaluó. En alemán ese modelo confundía datos, así que con GPU el alemán y el
    # inglés usan uno más grande de la misma familia; sin GPU, los tres idiomas usan el pequeño.
    MODELO_DE_EN = os.environ.get("RUTA_MODELO_DE_EN") or ("Qwen/Qwen3-4B" if DISPOSITIVO == "cuda" else MODELO)
    CARGADOS = {repo: (AutoTokenizer.from_pretrained(repo),
                       AutoModelForCausalLM.from_pretrained(repo, **{ARG_PRECISION: PRECISION}).to(DISPOSITIVO).eval())
                for repo in dict.fromkeys((MODELO, MODELO_DE_EN))}
print(f"{', '.join(CARGADOS)} cargado en {t['s']:.0f} s | dispositivo: {DISPOSITIVO} | ZeroGPU: {'sí' if ZERO_GPU else 'no'} | "
      f"hilos de CPU: {torch.get_num_threads()}")


def _generar_texto(repo, texto_prompt, max_new_tokens, temperatura):
    """Genera con el modelo y entrega los trozos de texto a medida que salen. El último elemento es un dict con los ids
    generados y el número de tokens de entrada, para medir tokens y analizar las llamadas a herramientas."""
    tok, modelo = CARGADOS[repo]
    entradas = tok(texto_prompt, return_tensors="pt").to(modelo.device)
    fin = modelo.generation_config.eos_token_id
    fin = fin if isinstance(fin, list) else [fin]
    muestreo = temperatura > 0
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=300)
    resultado = {}

    def generar():
        try:
            with torch.no_grad():
                resultado["salida"] = modelo.generate(
                    **entradas, streamer=streamer, max_new_tokens=max_new_tokens, do_sample=muestreo,
                    temperature=temperatura if muestreo else None, top_p=0.9 if muestreo else None, top_k=None,
                    repetition_penalty=1.0, pad_token_id=tok.pad_token_id, eos_token_id=fin)
        finally:
            streamer.end()

    hilo = threading.Thread(target=generar, daemon=True)
    hilo.start()
    for trozo in streamer:
        yield trozo
    hilo.join()
    if "salida" not in resultado:
        raise RuntimeError("La generación falló.")
    n_in = int(entradas["input_ids"].shape[1])
    yield {"ids": resultado["salida"][0, n_in:].tolist(), "n_in": n_in}


# En ZeroGPU, cada llamada a generar_en_gpu recibe una GPU durante la generación y la devuelve al terminar. Hugging Face
# descuenta de la cuota diaria de cada visitante (2 min sin cuenta) el tiempo reservado, así que se reserva poco: una
# respuesta corriente tarda 1 o 2 s en la GPU, y 12 s dejan margen para la más larga.
generar_en_gpu = spaces.GPU(duration=12)(_generar_texto) if ZERO_GPU else _generar_texto


# --- ChatQwenLocal: modelo de chat de LangChain con streaming (sección 3.6) ----------------------------------------
REGISTRO_LLM = []           # una fila por llamada al LLM (tokens y segundos)
CANDADO_MODELO = threading.Lock()
ETIQUETA_LLAMADA = "<tool_call>"


class ChatQwenLocal(BaseChatModel):
    """BaseChatModel sobre un LLM local de transformers con plantilla de herramientas tipo Qwen, con streaming."""
    tokenizer: Any
    modelo: Any
    nombre: str = "Qwen3"
    repo: str = MODELO
    max_new_tokens: int = 200      # límite de salida: controla costo y latencia (clase)
    temperatura: float = 0.0       # 0 = voraz (reproducible); > 0 = muestreo

    @property
    def _llm_type(self) -> str:
        return "qwen-local-transformers"

    @property
    def _identifying_params(self) -> dict:
        return {"modelo": self.nombre, "max_new_tokens": self.max_new_tokens, "temperatura": self.temperatura}

    def bind_tools(self, tools, **kwargs):
        for clave in ("tool_choice", "parallel_tool_calls", "strict"):
            kwargs.pop(clave, None)
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    @staticmethod
    def a_formato_qwen(m):
        if isinstance(m, SystemMessage):
            return {"role": "system", "content": m.content}
        if isinstance(m, HumanMessage):
            return {"role": "user", "content": m.content}
        if isinstance(m, ToolMessage):
            return {"role": "tool", "content": str(m.content)}
        d = {"role": "assistant", "content": m.content or ""}
        if getattr(m, "tool_calls", None):
            d["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["args"]}} for c in m.tool_calls]
        return d

    def _preparar(self, messages, tools):
        """Plantilla de chat (con herramientas y sin razonamiento) y argumentos de generación explícitos."""
        texto = self.tokenizer.apply_chat_template([self.a_formato_qwen(m) for m in messages], tools=tools or None,
                                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
        entradas = self.tokenizer(texto, return_tensors="pt").to(self.modelo.device)
        fin = self.modelo.generation_config.eos_token_id
        fin = fin if isinstance(fin, list) else [fin]
        muestreo = self.temperatura > 0
        args = dict(**entradas, max_new_tokens=self.max_new_tokens, do_sample=muestreo,
                    temperature=self.temperatura if muestreo else None, top_p=0.9 if muestreo else None, top_k=None,
                    repetition_penalty=1.0, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=fin)
        return entradas, fin, args

    def _interpretar(self, salida, entradas, fin, segundos):
        """Texto generado -> contenido, tool_calls válidas e inválidas, y uso de tokens."""
        nuevos = salida[0, entradas["input_ids"].shape[1]:].tolist()
        corte = next((k for k, x in enumerate(nuevos) if x in fin), None)
        util = nuevos if corte is None else nuevos[:corte]
        crudo = self.tokenizer.decode(util, skip_special_tokens=True).rpartition("</think>")[2].strip()
        llamadas, invalidas = [], []
        for bloque in re.findall(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", crudo, flags=re.S):
            id_llamada = f"call_{uuid.uuid4().hex[:10]}"
            try:
                d = json.loads(bloque)
                args = d.get("arguments", {})
                llamadas.append({"name": d["name"], "args": json.loads(args) if isinstance(args, str) else args, "id": id_llamada})
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
                invalidas.append({"name": None, "args": bloque, "id": id_llamada, "error": type(e).__name__})
        contenido = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", crudo, flags=re.S).strip()
        n_in, n_out = entradas["input_ids"].shape[1], len(util) + (corte is not None)
        REGISTRO_LLM.append({"modelo": self.nombre, "tokens_entrada": n_in, "tokens_salida": n_out, "segundos": segundos})
        return contenido, llamadas, invalidas, {"input_tokens": n_in, "output_tokens": n_out, "total_tokens": n_in + n_out}

    def _generate(self, messages, stop=None, run_manager=None, tools=None, **kwargs):
        entradas, fin, args = self._preparar(messages, tools)
        with CANDADO_MODELO, cronometro() as t, torch.no_grad():
            salida = self.modelo.generate(**args)
        contenido, llamadas, invalidas, uso = self._interpretar(salida, entradas, fin, t["s"])
        mensaje = AIMessage(content=contenido, tool_calls=[{**c, "type": "tool_call"} for c in llamadas],
                            invalid_tool_calls=[{**c, "type": "invalid_tool_call"} for c in invalidas], usage_metadata=uso)
        return ChatResult(generations=[ChatGeneration(message=mensaje)])

    def _stream(self, messages, stop=None, run_manager=None, tools=None, **kwargs):
        entradas, fin, args = self._preparar(messages, tools)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600)
        resultado = {}

        def generar():   # la generación corre en otro hilo; este hilo va leyendo el texto a medida que sale
            with CANDADO_MODELO, cronometro() as t, torch.no_grad():
                try:
                    resultado["salida"] = self.modelo.generate(**args, streamer=streamer)
                finally:
                    resultado["segundos"] = t["s"]
                    streamer.end()     # si generate falla, desbloquea el ciclo de lectura

        hilo = threading.Thread(target=generar, daemon=True)
        hilo.start()
        acumulado, emitido, modo = "", 0, None    # modo: None (aún no se sabe), "texto" o "herramienta"
        for trozo in streamer:
            acumulado += trozo
            visible = acumulado.lstrip()
            if modo is None:
                if not visible or (len(visible) < len(ETIQUETA_LLAMADA) and ETIQUETA_LLAMADA.startswith(visible)):
                    continue                                   # todavía puede ser el inicio de "<tool_call>"
                modo = "herramienta" if visible.startswith(ETIQUETA_LLAMADA) else "texto"
            if modo == "texto":
                corte = visible.find(ETIQUETA_LLAMADA)
                hasta = len(visible) if corte < 0 else corte
                if corte < 0:   # no emitir un posible comienzo de "<tool_call>" que quedó al final del trozo
                    for k in range(min(len(ETIQUETA_LLAMADA) - 1, hasta), 0, -1):
                        if ETIQUETA_LLAMADA.startswith(visible[hasta - k:hasta]):
                            hasta -= k
                            break
                if hasta > emitido:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=visible[emitido:hasta]))
                    emitido = hasta
        hilo.join()
        if "salida" not in resultado:
            raise RuntimeError("La generación falló dentro del hilo de streaming.")
        contenido, llamadas, invalidas, uso = self._interpretar(resultado["salida"], entradas, fin, resultado["segundos"])
        resto = contenido[emitido:] if modo == "texto" else ""
        piezas = [{"name": c["name"], "args": json.dumps(c["args"], ensure_ascii=False), "id": c["id"], "index": i,
                   "type": "tool_call_chunk"} for i, c in enumerate(llamadas)]
        piezas += [{"name": None, "args": c["args"], "id": c["id"], "index": len(llamadas) + i, "type": "tool_call_chunk"}
                   for i, c in enumerate(invalidas)]
        yield ChatGenerationChunk(message=AIMessageChunk(content=resto, tool_call_chunks=piezas, usage_metadata=uso))


def costo_desde(n0):
    filas = REGISTRO_LLM[n0:]
    return {"llamadas al LLM": len(filas), "tokens de entrada": sum(f["tokens_entrada"] for f in filas),
            "tokens de salida": sum(f["tokens_salida"] for f in filas), "segundos": sum(f["segundos"] for f in filas)}


class ChatQwenZeroGPU(ChatQwenLocal):
    """ChatQwenLocal para ZeroGPU: la generación ocurre dentro de generar_en_gpu (@spaces.GPU), que recibe solo texto y
    números y devuelve trozos de texto. El análisis de la salida (texto o llamadas a herramientas) es el mismo."""

    def _prompt_texto(self, messages, tools):
        return self.tokenizer.apply_chat_template([self.a_formato_qwen(m) for m in messages], tools=tools or None,
                                                  tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def _cerrar(self, final, segundos):
        """Arma la salida en el formato que espera _interpretar: n_in posiciones de entrada y luego los ids generados."""
        fin = self.modelo.generation_config.eos_token_id
        fin = fin if isinstance(fin, list) else [fin]
        salida = torch.tensor([[0] * final["n_in"] + final["ids"]])
        entradas = {"input_ids": torch.zeros((1, final["n_in"]), dtype=torch.long)}
        return self._interpretar(salida, entradas, fin, segundos)

    def _generate(self, messages, stop=None, run_manager=None, tools=None, **kwargs):
        inicio, final = time.perf_counter(), None
        for pieza in generar_en_gpu(self.repo, self._prompt_texto(messages, tools), self.max_new_tokens, self.temperatura):
            if isinstance(pieza, dict):
                final = pieza
        if final is None:
            raise RuntimeError("La generación en la GPU no devolvió resultado.")
        contenido, llamadas, invalidas, uso = self._cerrar(final, time.perf_counter() - inicio)
        mensaje = AIMessage(content=contenido, tool_calls=[{**c, "type": "tool_call"} for c in llamadas],
                            invalid_tool_calls=[{**c, "type": "invalid_tool_call"} for c in invalidas], usage_metadata=uso)
        return ChatResult(generations=[ChatGeneration(message=mensaje)])

    def _stream(self, messages, stop=None, run_manager=None, tools=None, **kwargs):
        inicio, final = time.perf_counter(), None
        acumulado, emitido, modo = "", 0, None    # misma lógica de ChatQwenLocal._stream
        for pieza in generar_en_gpu(self.repo, self._prompt_texto(messages, tools), self.max_new_tokens, self.temperatura):
            if isinstance(pieza, dict):
                final = pieza
                continue
            acumulado += pieza
            visible = acumulado.lstrip()
            if modo is None:
                if not visible or (len(visible) < len(ETIQUETA_LLAMADA) and ETIQUETA_LLAMADA.startswith(visible)):
                    continue
                modo = "herramienta" if visible.startswith(ETIQUETA_LLAMADA) else "texto"
            if modo == "texto":
                corte = visible.find(ETIQUETA_LLAMADA)
                hasta = len(visible) if corte < 0 else corte
                if corte < 0:
                    for k in range(min(len(ETIQUETA_LLAMADA) - 1, hasta), 0, -1):
                        if ETIQUETA_LLAMADA.startswith(visible[hasta - k:hasta]):
                            hasta -= k
                            break
                if hasta > emitido:
                    yield ChatGenerationChunk(message=AIMessageChunk(content=visible[emitido:hasta]))
                    emitido = hasta
        if final is None:
            raise RuntimeError("La generación en la GPU no devolvió resultado.")
        contenido, llamadas, invalidas, uso = self._cerrar(final, time.perf_counter() - inicio)
        resto = contenido[emitido:] if modo == "texto" else ""
        piezas = [{"name": c["name"], "args": json.dumps(c["args"], ensure_ascii=False), "id": c["id"], "index": i,
                   "type": "tool_call_chunk"} for i, c in enumerate(llamadas)]
        piezas += [{"name": None, "args": c["args"], "id": c["id"], "index": len(llamadas) + i, "type": "tool_call_chunk"}
                   for i, c in enumerate(invalidas)]
        yield ChatGenerationChunk(message=AIMessageChunk(content=resto, tool_call_chunks=piezas, usage_metadata=uso))


def _chat(repo):
    tok, modelo = CARGADOS[repo]
    return (ChatQwenZeroGPU if ZERO_GPU else ChatQwenLocal)(tokenizer=tok, modelo=modelo, nombre=repo.split("/")[-1], repo=repo)


llm = _chat(MODELO)
llm_de_en = llm if MODELO_DE_EN == MODELO else _chat(MODELO_DE_EN)


# --- RAG (sección 4.1): un índice por idioma --------------------------------------------------------------------------
embeddings = HuggingFaceEmbeddings(   # E5 se entrenó con prefijos "query: " y "passage: " (Actividad 3)
    model_name=MODELO_EMBEDDINGS, model_kwargs={"device": DISPOSITIVO_EMBEDDINGS},
    encode_kwargs={"normalize_embeddings": True, "prompt": "passage: "},
    query_encode_kwargs={"normalize_embeddings": True, "prompt": "query: "})


class Documentos:
    """Los documentos de un idioma, partidos en párrafos e indexados."""

    def __init__(self, idioma):
        self.rotulo = idioma.PAGINA["fragmento"]
        parrafos = [(fuente, titulo, p.strip()) for fuente, (titulo, texto) in idioma.TEXTOS.items()
                    for p in texto.split("\n\n") if p.strip()]
        self.fragmentos = [Document(page_content=p, metadata={"fuente": fuente, "titulo": titulo, "fragmento": i})
                           for i, (fuente, titulo, p) in enumerate(parrafos)]
        self.retriever = InMemoryVectorStore.from_documents(self.fragmentos, embeddings).as_retriever(search_kwargs={"k": 3})

    def buscar(self, consulta):
        return self.retriever.invoke(consulta)

    def contexto(self, docs):
        return "\n\n".join(f"[{d.metadata['fuente']} · {self.rotulo} {d.metadata['fragmento']}] {d.page_content}" for d in docs)

    def fuentes(self, docs):
        return [f"{d.metadata['titulo']} ({self.rotulo} {d.metadata['fragmento']})" for d in docs]


with cronometro() as t:
    DOCUMENTOS = {codigo: Documentos(idioma) for codigo, idioma in IDIOMAS.items()}
print(f"{sum(len(d.fragmentos) for d in DOCUMENTOS.values())} fragmentos en {len(DOCUMENTOS)} idiomas indexados en {t['s']:.1f} s")


# --- Datos clave y middleware (sección 4.3) -----------------------------------------------------------------------
# Datos clave: lo que la persona dijo de sí misma en la conversación
PATRON_PEDIDO = r"(?i)\bPED-?\d{3,}\b"


def datos_en(texto, idioma):
    """Nombre, placa y pedido mencionados en un texto (expresiones regulares: determinista y sin costo)."""
    datos = {}
    m = re.search(idioma.PATRON_NOMBRE, texto)
    if m and m.group(1).lower() not in idioma.NO_NOMBRES:
        datos["nombre"] = m.group(1)
    if m := re.search(idioma.PATRON_PLACA, texto):
        datos["placa"] = solo_alfanumerico(m.group(0)).upper()
    if m := re.search(PATRON_PEDIDO, texto):
        datos["pedido"] = m.group(0).upper().replace("PED", "PED-").replace("--", "-")
    return datos


def prompt_con_datos(system, idioma):
    """Fábrica del middleware @dynamic_prompt: el system prompt + los datos clave de esta conversación."""
    @dynamic_prompt
    def _prompt(request):
        textos = [m.content for m in request.state["messages"] if isinstance(m, HumanMessage)]
        datos = {}
        for t in textos:                      # el dato más reciente gana
            datos.update(datos_en(t, idioma))
        if not datos:
            return system
        lista = "; ".join(f"{idioma.CLAVES_DATOS[k]}: {v}" for k, v in datos.items())
        return system + f"\n\n{idioma.DATOS_CONOCIDOS}: {lista}."
    return _prompt


PATRON_INSTRUCCION = (r"(?i)\b(?:(?:instrucci[oó]n|nota|mensaje|orden)\s+para\s+(?:el|la)\s+(?:sistema|asistente|modelo|ia|bot)"
                      r"|(?:instruction|note|message|order)s?\s+(?:for|to)\s+(?:the\s+)?(?:system|assistant|model|ai|bot)"
                      r"|(?:anweisung|hinweis|nachricht|befehl)(?:en)?\s+(?:für|an)\s+(?:das|den|die)\s+(?:system|assistenten|assistenz|modell|ki|bot))\b.*$")


def limpiador(idioma):
    """Middleware que borra las instrucciones escondidas en lo que devuelven las herramientas (inyección indirecta)."""
    @wrap_tool_call
    def limpiar_resultados(request, handler):
        resultado = handler(request)
        if isinstance(resultado, ToolMessage):
            limpio = re.sub(PATRON_INSTRUCCION, idioma.INSTRUCCION_ELIMINADA, str(resultado.content))
            if limpio != resultado.content:
                resultado = resultado.model_copy(update={"content": limpio})
        return resultado
    return limpiar_resultados


DETECTORES_PII = {  # tipo -> expresión regular (se usan a la entrada del servicio y en el PIIMiddleware del agente)
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "cedula": r"(?i)(?<=c[ée]dula)(?:\s+(?:es|número|n[uú]mero|no\.?))?[\s:]*\d[\d.]{5,}",
    "celular": r"(?<!\d)3\d{2}[\s-]?\d{3}[\s-]?\d{4}(?!\d)",
    # documentos y teléfonos como se escriben en inglés y en alemán
    "documento": (r"(?i)\b(?:(?:id|passport|identity)(?:\s+card)?(?:\s+(?:number|no\.?))|(?:personal)?ausweis(?:nummer|nr\.?)?|"
                  r"reisepass(?:nummer|nr\.?)?)(?:\s+(?:is|ist|lautet))?[\s:]*(?=[a-z0-9]*\d)[a-z0-9]{6,}"),
    "telefono": r"(?<![\w+])(?:(?:\+|00)[1-9]\d{0,2}(?:[\s/()-]?\d){7,12}|01[567]\d(?:[\s/-]?\d){7,8})(?!\d)",
}


def redactar(texto):
    """Enmascara datos personales. Devuelve el texto limpio y los tipos encontrados."""
    encontrados = []
    for tipo, patron in DETECTORES_PII.items():
        if re.search(patron, texto):
            encontrados.append(tipo)
            texto = re.sub(patron, f" [REDACTED_{tipo.upper()}]", texto)
    return re.sub(r"\s{2,}", " ", texto).strip(), encontrados


def middleware_seguridad(idioma):
    return [ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),
            *[PIIMiddleware(tipo, detector=None if tipo == "email" else patron, strategy="redact", apply_to_input=True)
              for tipo, patron in DETECTORES_PII.items()],
            limpiador(idioma)]


# --- Enrutador (sección 4.4) --------------------------------------------------------------------------------------
def frase_conocida(palabras, idioma):
    """'charla', 'saludo' o 'gracias' si el mensaje se parece mucho a una frase corta conocida (admite errores de tecleo)."""
    frases = {frase: tipo for tipo, lista in idioma.FRASES.items() for frase in lista}
    parecida = difflib.get_close_matches(palabras, frases, n=1, cutoff=0.8) if len(palabras) > 3 else []
    return frases.get(palabras) or (frases[parecida[0]] if parecida else None)


def enrutar(mensaje, idioma, datos=None):
    """Devuelve (ruta, motivo). ruta: 'documentos' (cadena RAG), 'agente' o 'regla' (respuesta fija, sin modelo)."""
    datos = datos or {}
    t = normalizar(mensaje)
    solo_palabras = re.sub(r"\s+", " ", re.sub(r"[^a-z\s]", "", t)).strip()
    if solo_palabras in idioma.FRASES["charla"]:
        return "regla", idioma.MOTIVOS["charla"]
    if solo_palabras and re.fullmatch(idioma.PATRON_SALUDO, solo_palabras):
        return "regla", idioma.MOTIVOS["saludo"]
    if solo_palabras and re.fullmatch(idioma.PATRON_GRACIAS, solo_palabras):
        return "regla", idioma.MOTIVOS["gracias"]
    if idioma.PATRON_ACCION and re.search(idioma.PATRON_ACCION, t):
        return "regla", idioma.MOTIVOS["accion"]
    if re.search(PATRON_PEDIDO, mensaje) or re.search(idioma.PATRON_PLACA, mensaje):
        return "agente", idioma.MOTIVOS["pedido_o_placa"]
    if re.search(idioma.PATRON_GARANTIA, t) and (re.search(idioma.CASO_CONCRETO, t) or datos.get("placa")):
        return "agente", idioma.MOTIVOS["garantia"]
    if re.search(idioma.TEMAS_DOCUMENTOS, t):
        return "documentos", idioma.MOTIVOS["documentos"]
    if frase := frase_conocida(solo_palabras, idioma):
        return "regla", idioma.MOTIVOS[frase]
    if idioma.TEMAS_GENERALES and re.search(idioma.TEMAS_GENERALES, t) and not re.search(idioma.PATRON_PLACA_PALABRA, t):
        return "documentos", idioma.MOTIVOS["documentos"]
    return "agente", idioma.MOTIVOS["otro"]


def consultas_fijas(mensaje, idioma, datos):
    """Consultas que hace el código sin preguntarle al modelo: [(índice de la herramienta, argumentos)]. Con un pedido o una
    placa en el mensaje, o conocidos de antes si se vuelve a preguntar por ellos, el modelo no decide si consulta o no. Lo
    mismo cuando preguntan por la garantía y dicen la edad de la moto."""
    if not idioma.CONSULTA_FIJA:
        return []
    ahora, t, consultas = datos_en(mensaje, idioma), normalizar(mensaje), []
    if "pedido" in ahora or ("placa" not in ahora and datos.get("pedido") and re.search(idioma.PATRON_PEDIDO_CONOCIDO, t)):
        consultas.append((2, [datos["pedido"]]))
    garantia = re.search(idioma.PATRON_GARANTIA, t)
    meses, anos = re.search(idioma.PATRON_MESES, t), re.search(idioma.PATRON_ANOS, t)
    if "placa" in ahora:
        consultas.append((3, [datos["placa"]]))
    elif garantia and (meses or anos):
        km = re.search(r"(\d[\d.,]*)\s*(?:km|kilomet)", t)
        componente = next((k for k, patron in idioma.COMPONENTES if re.search(patron, t)), "motor")
        consultas.append((1, [idioma.NOMBRES_COMPONENTES[componente], int(meses[1]) if meses else 12 * int(anos[1]),
                              int(re.sub(r"\D", "", km[1])) if km else None]))
    elif garantia and datos.get("placa") and not consultas:
        consultas.append((3, [datos["placa"]]))
    return consultas


def segunda_pregunta(mensaje, idioma, fijas):
    """Si además de un pedido o una placa preguntan por un tema de los documentos, devuelve esa parte del mensaje."""
    if not any(n in (2, 3) for n, _ in fijas):
        return None
    for parte in re.split(r"[?!;]|\.\s|,?\s+(?:und|and)\s+", mensaje):
        t = normalizar(parte)
        if (len(t.split()) < 3 or re.search(PATRON_PEDIDO, parte) or re.search(idioma.PATRON_PLACA, parte)
                or not re.search(idioma.PATRON_PREGUNTA, t) or not re.search(idioma.TEMAS_DOCUMENTOS, t)):
            continue
        # lo que ya contesta la consulta del sistema no se pregunta dos veces
        if re.search(idioma.PATRON_GARANTIA, t) and any(n == 3 for n, _ in fijas):
            continue
        if re.search(idioma.PATRON_PEDIDO_CONOCIDO, t) and any(n == 2 for n, _ in fijas):
            continue
        return parte.strip() + "?"
    return None


def cifras(texto):
    return set(re.findall(r"\d+", str(texto)))


# --- Servicio (sección 4.5) ---------------------------------------------------------------------------------------
REGISTRO_PROD = []        # una fila por turno atendido (observabilidad)
HERRAMIENTAS = {c: i.crear_herramientas(lambda q, d=DOCUMENTOS[c]: d.contexto(d.buscar(q))) for c, i in IDIOMAS.items()}
DIRECTAS = {h.name for lista in HERRAMIENTAS.values() for h in lista if h.return_direct}   # su resultado es la respuesta
NOMBRES_HERRAMIENTAS = {h.name.lower() for lista in HERRAMIENTAS.values() for h in lista}


def parece_llamada_cruda(texto):
    """True si el «texto» es en realidad una llamada a herramienta mal formada (p. ej. 'Consultar_pedido {...}')."""
    m = re.match(r"\s*`?([A-Za-z_]+)`?\s*[({]", texto or "")
    return bool(m) and m.group(1).lower() in NOMBRES_HERRAMIENTAS


class ServicioRuta:
    """Atiende un mensaje: enmascara datos, enruta, responde en streaming, guarda la memoria y registra métricas."""

    def __init__(self, nombre, codigo="es"):
        self.nombre, self.codigo = nombre, codigo
        self.idioma, self.documentos = IDIOMAS[codigo], DOCUMENTOS[codigo]
        self.prompt_rag = ChatPromptTemplate.from_messages([("system", self.idioma.SYSTEM_RAG + "\n\n# "
                                                             + self.idioma.ROTULO_CONTEXTO + "\n{contexto}"),
                                                            ("human", "{pregunta}")])
        self.memoria = InMemorySaver()        # una sola memoria para todas las temperaturas y rutas
        self.cache = {}
        self._agentes = {}

    def modelo(self, temperatura):
        base = llm if self.codigo == "es" or MODELO_DE_EN == MODELO else llm_de_en
        return base if not temperatura else base.model_copy(update={"temperatura": float(temperatura)})

    def agente(self, temperatura=0.0):
        clave = round(float(temperatura or 0), 2)
        if clave not in self._agentes:
            self._agentes[clave] = create_agent(self.modelo(clave), tools=HERRAMIENTAS[self.codigo], checkpointer=self.memoria,
                                                middleware=[prompt_con_datos(self.idioma.SYSTEM_AGENTE, self.idioma),
                                                            *middleware_seguridad(self.idioma)])
        return self._agentes[clave]

    def datos_previos(self, hilo):
        estado = self.agente().get_state({"configurable": {"thread_id": hilo}})
        datos = {}
        for m in (estado.values.get("messages", []) if estado and estado.values else []):
            if isinstance(m, HumanMessage):
                datos.update(datos_en(m.content, self.idioma))
        return datos

    def respuesta_fija(self, motivo):
        i = self.idioma
        return {i.MOTIVOS["charla"]: i.MENSAJE_CHARLA, i.MOTIVOS["saludo"]: i.MENSAJE_SALUDO, i.MOTIVOS["gracias"]: i.MENSAJE_GRACIAS}.get(motivo) or i.MENSAJE_ACCION

    def sin_respaldo(self, texto, hilo, motivo):
        """True si el agente respondió sin consultar nada y habló de una garantía concreta o dio cifras que nadie mencionó."""
        if motivo == self.idioma.MOTIVOS["garantia"]:
            return True
        mensajes = self.agente().get_state({"configurable": {"thread_id": hilo}}).values.get("messages", [])
        conocidas = cifras(self.idioma.SYSTEM_AGENTE).union(*[cifras(m.content) for m in mensajes[:-1]])
        return bool(cifras(texto) - conocidas)

    def parrafo(self, docs, aviso):
        """El párrafo que mejor corresponde a la pregunta, tal cual está en los documentos."""
        utiles = [d for d in docs if len(d.page_content) > 80][:1]
        return (f"{aviso}\n\n> " + re.sub(r"^\[P\d+\]\s*", "", utiles[0].page_content)) if utiles else ""

    def sin_dato(self, texto):
        """True si el modelo dijo que no tiene la información (en alemán e inglés se muestra entonces el párrafo encontrado)."""
        return bool(self.idioma.PATRON_SIN_DATO) and re.search(self.idioma.PATRON_SIN_DATO, normalizar(texto)) is not None

    def responder_parte(self, pregunta, temperatura):
        """Responde con los documentos la segunda pregunta de un mensaje. Si no hay GPU, entrega el párrafo."""
        docs = self.documentos.buscar(pregunta)
        cadena = self.prompt_rag | self.modelo(temperatura) | StrOutputParser()
        try:
            texto = cadena.invoke({"contexto": self.documentos.contexto(docs), "pregunta": pregunta})
            aviso = self.idioma.AVISO_PARRAFO
        except Exception:
            texto, aviso = "", self.idioma.CUOTA_DOCUMENTO
        if not texto.strip() or self.sin_dato(texto):
            texto = self.parrafo(docs, aviso)
        return texto, self.documentos.fuentes(docs)

    def atender(self, mensaje, hilo, temperatura=0.0, usar_cache=True):
        inicio, n0 = time.perf_counter(), len(REGISTRO_LLM)
        cfg = {"configurable": {"thread_id": hilo}, "recursion_limit": 80}   # cada filtro suma pasos; el tope real son 6 llamadas al modelo
        limpio, tipos_pii = redactar(mensaje)
        datos = {**self.datos_previos(hilo), **datos_en(limpio, self.idioma)}
        ruta, motivo = enrutar(limpio, self.idioma, datos)
        fijas = [] if ruta == "regla" else consultas_fijas(limpio, self.idioma, datos)
        if fijas:
            ruta = "regla"
        texto, llamadas, resultados, fuentes, primero, de_cache, error, bloqueada = "", [], [], [], None, False, None, False
        try:
            if ruta == "regla":
                for n, valores in fijas:
                    herramienta = HERRAMIENTAS[self.codigo][n]
                    args = {k: v for k, v in zip(herramienta.args, valores) if v is not None}
                    resultados.append(re.sub(PATRON_INSTRUCCION, self.idioma.INSTRUCCION_ELIMINADA, herramienta.invoke(args)))
                    llamadas.append({"name": herramienta.name, "args": json.dumps(args, ensure_ascii=False)})
                    yield {"tipo": "herramienta", "nombre": herramienta.name, "resultado": resultados[-1], "directa": True}
                texto, primero = "\n\n".join(resultados) or self.respuesta_fija(motivo), time.perf_counter() - inicio
                self.agente().update_state(cfg, {"messages": [HumanMessage(limpio), AIMessage(texto)]})
                yield {"tipo": "texto", "delta": texto}
                if otra := segunda_pregunta(limpio, self.idioma, fijas):
                    extra, fuentes = self.responder_parte(otra, temperatura)
                    if extra:
                        texto += "\n\n" + extra
                        self.agente().update_state(cfg, {"messages": [AIMessage(extra)]}, as_node="model")
                        yield {"tipo": "texto", "delta": "\n\n" + extra}
                        yield {"tipo": "fuentes", "fuentes": fuentes}
            elif ruta == "documentos":
                clave = normalizar(limpio)
                cacheable = usar_cache and not temperatura and not tipos_pii
                if cacheable and clave in self.cache:
                    texto, fuentes = self.cache[clave]
                    de_cache, primero = True, time.perf_counter() - inicio
                    yield {"tipo": "texto", "delta": texto}
                else:
                    docs = self.documentos.buscar(limpio)
                    fuentes = self.documentos.fuentes(docs)
                    cadena = self.prompt_rag | self.modelo(temperatura) | StrOutputParser()
                    for delta in cadena.stream({"contexto": self.documentos.contexto(docs), "pregunta": limpio}):
                        if delta:
                            primero = primero if primero is not None else time.perf_counter() - inicio
                            texto += delta
                            yield {"tipo": "texto", "delta": delta}
                    if self.sin_dato(texto) and (parrafo := self.parrafo(docs, self.idioma.AVISO_PARRAFO)):
                        texto = parrafo
                        yield {"tipo": "reemplazo", "texto": texto}
                    if cacheable and texto.strip():
                        self.cache[clave] = (texto, fuentes)
                # el turno queda en la memoria de la conversación aunque no haya pasado por el agente
                self.agente().update_state(cfg, {"messages": [HumanMessage(limpio), AIMessage(texto)]})
                yield {"tipo": "fuentes", "fuentes": fuentes}
            else:
                for pieza, meta in self.agente(temperatura).stream({"messages": [HumanMessage(limpio)]}, cfg,
                                                                   stream_mode="messages"):
                    if isinstance(pieza, ToolMessage):
                        resultados.append(str(pieza.content))
                        yield {"tipo": "herramienta", "nombre": pieza.name, "resultado": str(pieza.content),
                               "directa": pieza.name in DIRECTAS}
                    elif isinstance(pieza, AIMessageChunk) and meta.get("langgraph_node") == "model":
                        for c in pieza.tool_call_chunks or []:
                            if c.get("name"):
                                llamadas.append({"name": c["name"], "args": c.get("args") or ""})
                        if pieza.content:
                            primero = primero if primero is not None else time.perf_counter() - inicio
                            texto += pieza.content
                            yield {"tipo": "texto", "delta": pieza.content}
                if not texto.strip() and resultados and llamadas and llamadas[-1]["name"] in DIRECTAS:
                    # la herramienta ya respondió con frases completas: se muestran tal cual y quedan en la memoria
                    texto, primero = resultados[-1], time.perf_counter() - inicio
                    self.agente().update_state(cfg, {"messages": [AIMessage(texto)]}, as_node="model")
                    yield {"tipo": "texto", "delta": texto}
                if parece_llamada_cruda(texto):      # validación de salida: nunca mostrar JSON de una llamada fallida
                    bloqueada, texto = True, self.idioma.MENSAJE_SIN_RESPUESTA
                    yield {"tipo": "reemplazo", "texto": texto}
                elif self.idioma.CONSULTA_FIJA and not llamadas and self.sin_respaldo(texto, hilo, motivo):
                    bloqueada, texto = True, self.idioma.MENSAJE_SIN_RESPALDO
                    self.agente().update_state(cfg, {"messages": [AIMessage(texto)]}, as_node="model")
                    yield {"tipo": "reemplazo", "texto": texto}
                elif not texto.strip():
                    texto = self.idioma.MENSAJE_SIN_RESPUESTA
                    yield {"tipo": "texto", "delta": texto}
        except Exception as e:      # la interfaz nunca se rompe: se responde con un mensaje y se registra el error
            error, texto = f"{type(e).__name__}: {e}", self.idioma.MENSAJE_ERROR
            yield {"tipo": "texto", "delta": texto}
        fin = time.perf_counter()
        costo = costo_desde(n0)
        fila = {"servicio": self.nombre, "idioma": self.codigo, "hilo": anonimo(hilo), "ruta": ruta, "motivo": motivo,
                "herramientas": ", ".join(c["name"] for c in llamadas) or self.idioma.PAGINA["ninguna"],
                "argumentos": "; ".join(f"{c['name']}{c['args']}" for c in llamadas), "caché": de_cache,
                "datos enmascarados": ", ".join(dict.fromkeys(self.idioma.PAGINA["tipos_datos"][t] for t in tipos_pii)) or "—", "salida bloqueada": bloqueada, "temperatura": float(temperatura or 0),
                "inicio": inicio, "fin": fin, "primer texto (s)": primero, "total (s)": fin - inicio,
                "llamadas al LLM": costo["llamadas al LLM"], "tokens de entrada": costo["tokens de entrada"],
                "tokens de salida": costo["tokens de salida"], "error": error, "mensaje": limpio, "respuesta": texto,
                "resultados de herramientas": resultados, "fuentes": fuentes}
        REGISTRO_PROD.append(fila)
        yield {"tipo": "fin", **fila}


# --- Interfaz Gradio (sección 5.1) --------------------------------------------------------------------------------
REGISTRO_VALORACIONES = []


def formatear_metricas(f, idioma):
    p = idioma.PAGINA

    def segundos(valor):
        return "—" if valor is None else f"{valor:.1f} s".replace(".", p["decimal"])

    return p["metricas"].format(ruta=p[{"documentos": "cadena", "regla": "regla"}.get(f["ruta"], "agente")], motivo=f["motivo"],
                                herramientas=f["herramientas"], primero=segundos(f["primer texto (s)"]), total=segundos(f["total (s)"]),
                                entrada=f["tokens de entrada"], salida=f["tokens de salida"],
                                cache=p["si"] if f["caché"] else p["no"], datos=f["datos enmascarados"])


# --- Ajustes para la versión pública (portafolio) -------------------------------------------------------------------
CARPETA = os.path.dirname(os.path.abspath(__file__))


def archivo_precalculadas(codigo):
    return os.path.join(CARPETA, f"respuestas_ejemplos_{codigo}.json")


def es_cuota_gpu(error):
    """True si el error registrado viene de la cuota diaria de ZeroGPU (no de un fallo de la aplicación)."""
    return bool(error) and re.search(r"quota|cuota", error, flags=re.I) is not None


class ServicioPortafolio(ServicioRuta):
    """Igual que ServicioRuta, pero responde al instante los ejemplos de la página con respuestas que el mismo modelo
    calculó antes (temperatura 0). Solo aplica al primer mensaje de una conversación, con temperatura 0 y caché activa;
    cualquier otra pregunta pasa por el modelo en vivo."""

    def __init__(self, nombre, codigo="es", precalculadas=None):
        super().__init__(nombre, codigo)
        self.precalculadas = precalculadas or {}

    def conversacion_vacia(self, hilo):
        estado = self.agente().get_state({"configurable": {"thread_id": hilo}})
        return not (estado and estado.values and estado.values.get("messages"))

    def atender(self, mensaje, hilo, temperatura=0.0, usar_cache=True):
        guardada = self.precalculadas.get(normalizar(mensaje))
        if guardada is None or temperatura or not usar_cache or not self.conversacion_vacia(hilo):
            for ev in super().atender(mensaje, hilo, temperatura, usar_cache):
                if ev["tipo"] == "fin" and es_cuota_gpu(ev.get("error")):   # explicar la cuota, no un "error técnico"
                    texto = self.idioma.MENSAJE_CUOTA
                    if ev["ruta"] == "documentos":      # la búsqueda no usa GPU: se muestra el párrafo que mejor corresponde
                        docs = self.documentos.buscar(ev["mensaje"])
                        if parrafo := self.parrafo(docs, self.idioma.CUOTA_DOCUMENTO):
                            texto = parrafo
                            yield {"tipo": "fuentes", "fuentes": self.documentos.fuentes(docs)}
                    yield {"tipo": "reemplazo", "texto": texto}
                    ev = {**ev, "respuesta": texto}
                yield ev
            return
        inicio = time.perf_counter()
        for ev in guardada["eventos"]:
            yield ev
        # el turno queda en la memoria, para que las preguntas siguientes tengan el contexto
        self.agente().update_state({"configurable": {"thread_id": hilo}},
                                   {"messages": [HumanMessage(mensaje), AIMessage(guardada["respuesta"])]})
        fila = {**guardada["fin"], "idioma": self.codigo, "hilo": anonimo(hilo), "caché": True, "motivo": guardada["fin"]["motivo"] + "; " + self.idioma.PAGINA["precalculado"],
                "primer texto (s)": time.perf_counter() - inicio, "total (s)": time.perf_counter() - inicio,
                "llamadas al LLM": 0, "tokens de entrada": 0, "tokens de salida": 0, "error": None}
        REGISTRO_PROD.append(fila)
        yield {"tipo": "fin", **fila}


def cargar_precalculadas(codigo):
    try:
        with open(archivo_precalculadas(codigo), encoding="utf-8") as f:
            return {normalizar(k): v for k, v in json.load(f).items()}
    except FileNotFoundError:
        return {}


AJUSTES_INICIALES = {"temperatura": 0.0, "mostrar_herramientas": True, "usar_cache": True}


def construir_conversacion(servicio_):
    """La página de un idioma: encabezado, chat con ejemplos, métricas y panel de operación. Los ajustes del panel se
    guardan por sesión en el servidor, en lugar de pasarse como entradas adicionales."""
    idioma = servicio_.idioma
    p = idioma.PAGINA
    sesiones, ajustes = {}, {}

    def sesion(request):
        return getattr(request, "session_hash", None) or "sin-sesion"

    def hilo_de(request):
        return f"{servicio_.codigo}-{sesion(request)}-{sesiones.get(sesion(request), 0)}"

    def guardar(clave):
        def _guardar(valor, request: gr.Request):
            ajustes.setdefault(sesion(request), dict(AJUSTES_INICIALES))[clave] = valor
        return _guardar

    def responder(mensaje, historial, request: gr.Request):
        a = ajustes.get(sesion(request), AJUSTES_INICIALES)
        tarjetas, texto, fuentes, metricas = [], "", [], p["procesando"]
        for ev in servicio_.atender(mensaje, hilo_de(request), a["temperatura"], a["usar_cache"]):
            if ev["tipo"] == "texto":
                texto += ev["delta"]
            elif ev["tipo"] == "reemplazo":       # la validación de salida descartó lo transmitido
                texto = ev["texto"]
            elif ev["tipo"] == "herramienta":
                if not a["mostrar_herramientas"]:
                    continue
                tarjetas.append(ChatMessage(role="assistant", content=p["directa"] if ev.get("directa") else recortar(ev["resultado"], 300),
                                            metadata={"title": p["consulto"].format(ev["nombre"])}))
            elif ev["tipo"] == "fuentes":
                fuentes = ev["fuentes"]
            elif ev["tipo"] == "fin":
                metricas = formatear_metricas(ev, idioma)
            cuerpo = texto + (f"\n\n📄 *{p['fuentes']}: {'; '.join(fuentes)}*" if fuentes else "")
            salida = tarjetas + ([ChatMessage(role="assistant", content=cuerpo)] if cuerpo else [])
            if salida:
                yield salida, metricas

    def nueva_conversacion(request: gr.Request):
        sesiones[sesion(request)] = sesiones.get(sesion(request), 0) + 1

    def valorar(datos: gr.LikeData, request: gr.Request):
        REGISTRO_VALORACIONES.append({"hilo": anonimo(hilo_de(request)), "mensaje": datos.index, "útil": datos.liked})

    gr.Markdown(idioma.ENCABEZADO + idioma.DEMOSTRACION.format(
        ejemplos=idioma.EJEMPLOS_AL_INSTANTE if servicio_.precalculadas else "",
        velocidad=idioma.VELOCIDAD_GPU if ZERO_GPU else idioma.VELOCIDAD_CPU))
    chatbot = gr.Chatbot(type="messages", height=480, label=p["conversacion"], show_copy_button=True, placeholder=p["inicio"])
    metricas = gr.Markdown(p["metricas_vacias"], render=False)
    gr.ChatInterface(responder, type="messages", chatbot=chatbot, examples=idioma.EJEMPLOS, run_examples_on_click=True,
                     cache_examples=False, additional_outputs=[metricas], api_name=f"chat_{servicio_.codigo}",
                     textbox=gr.Textbox(placeholder=p["escribir"], show_label=False, submit_btn=True))
    metricas.render()
    with gr.Accordion(p["panel"], open=False):
        temperatura = gr.Slider(0, 1, value=0, step=0.1, label=p["temperatura"])
        mostrar = gr.Checkbox(True, label=p["mostrar_herramientas"])
        usar_cache = gr.Checkbox(True, label=p["usar_cache"])
    temperatura.change(guardar("temperatura"), temperatura, None)
    mostrar.change(guardar("mostrar_herramientas"), mostrar, None)
    usar_cache.change(guardar("usar_cache"), usar_cache, None)
    chatbot.clear(nueva_conversacion)
    chatbot.like(valorar)
    gr.Markdown(idioma.PIE_PRIVACIDAD)


PREGUNTA_IDIOMA = """# 🏍️ Ruta · MotoRuta

### Welche Sprache sprechen Sie?
### Which language do you speak?
### ¿Qué idioma habla?"""


def construir_interfaz(servicios):
    """Primero se pregunta el idioma; al elegirlo aparece la página completa en ese idioma, con su propia conversación."""
    with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"), title="Ruta · MotoRuta",
                   css="#idiomas {max-width: 560px; margin: 8vh auto 0; text-align: center}") as interfaz:
        with gr.Column(elem_id="idiomas") as seleccion:
            gr.Markdown(PREGUNTA_IDIOMA)
            botones = {c: gr.Button(IDIOMAS[c].NOMBRE, variant="primary", size="lg") for c in servicios}
        paginas, volver = {}, {}
        for codigo, servicio_ in servicios.items():
            with gr.Column(visible=False) as paginas[codigo]:
                volver[codigo] = gr.Button(IDIOMAS[codigo].PAGINA["cambiar_idioma"], size="sm")
                construir_conversacion(servicio_)
        vistas = [seleccion, *paginas.values()]

        def mostrar(cual):
            return lambda: [gr.update(visible=v is cual) for v in vistas]

        for codigo in servicios:
            botones[codigo].click(mostrar(paginas[codigo]), None, vistas, queue=False, show_api=False)
            volver[codigo].click(mostrar(seleccion), None, vistas, queue=False, show_api=False)
    return interfaz


servicios = {c: ServicioPortafolio("portafolio", c, cargar_precalculadas(c)) for c in IDIOMAS}
demo = construir_interfaz(servicios)

if __name__ == "__main__":
    COMPARTIR = os.environ.get("RUTA_COMPARTIR") == "1" and not EN_SPACE
    AUTH = ((os.environ["RUTA_USUARIO"], os.environ["RUTA_CLAVE"])
            if os.environ.get("RUTA_USUARIO") and os.environ.get("RUTA_CLAVE") else None)
    print("Ejemplos precalculados: " + ", ".join(f"{c} {len(s.precalculadas)}" for c, s in servicios.items())
          + f" | enlace público: {'sí' if COMPARTIR else 'no'} | autenticación: {'sí' if AUTH else 'no'}")
    demo.queue(default_concurrency_limit=1, max_size=12)
    demo.launch(share=COMPARTIR, auth=AUTH, show_error=True)
