"""Importa la aplicación con un modelo y unos embeddings simulados: comprueba el programa, no la calidad del modelo."""
import json
import re
import sys
import zlib
from pathlib import Path

import langchain_huggingface
import transformers
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Nada:
    def to(self, *a):
        return self

    def eval(self):
        return self


class EmbeddingsSimulados(Embeddings):
    """Palabras en común: basta para encontrar un párrafo que repite las palabras de la pregunta."""

    def __init__(self, **kwargs):
        pass

    def embed_query(self, texto):
        v = [0.001] * 512
        for palabra in re.findall(r"\w{4,}", texto.lower()):
            v[zlib.crc32(palabra[:6].encode()) % 512] += 1.0
        return v

    def embed_documents(self, textos):
        return [self.embed_query(t) for t in textos]


class ModeloSimulado(BaseChatModel):
    """Llama las herramientas que tocan según el pedido o la placa y repite lo que devuelven."""
    temperatura: float = 0.0
    recibido: list = []

    @property
    def _llm_type(self):
        return "simulado"

    def bind_tools(self, tools, **kwargs):
        return self.bind(nombres=[t.name for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, nombres=None, **kwargs):
        self.recibido.append(messages)
        ultimo, texto = messages[-1], str(messages[-1].content)
        if nombres and isinstance(ultimo, HumanMessage):
            for patron, nombre, clave in ((r"PED-\d+", nombres[2], None), (r"[A-Z]{3}\d{2}[A-Z]", nombres[3], None)):
                if m := re.search(patron, texto):
                    argumento = {"consultar_pedido": "numero_pedido", "consultar_moto": "placa", "get_order": "order_number",
                                 "get_motorcycle": "licence_plate"}[nombre]
                    llamada = {"name": nombre, "args": {argumento: m.group(0)}, "id": "c1", "type": "tool_call"}
                    return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[llamada]))])
        if isinstance(ultimo, ToolMessage):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=texto))])
        contexto = str(messages[0].content).split("\n# ")[-1] if not nombres else "Hallo · Hello · Hola"
        parrafos = contexto.split("\n\n")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=parrafos[0].split("\n", 1)[-1]))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        m = self._generate(messages, **kwargs).generations[0].message
        piezas = [{"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": 0, "type": "tool_call_chunk"}
                  for c in m.tool_calls]
        yield ChatGenerationChunk(message=AIMessageChunk(content=m.content, tool_call_chunks=piezas))


transformers.AutoTokenizer.from_pretrained = lambda *a, **k: Nada()
transformers.AutoModelForCausalLM.from_pretrained = lambda *a, **k: Nada()
langchain_huggingface.HuggingFaceEmbeddings = EmbeddingsSimulados

import app  # noqa: E402

app.llm = ModeloSimulado()
