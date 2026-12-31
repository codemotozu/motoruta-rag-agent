# MotoRuta: RAG and agent assistant for customer service

A virtual assistant in **German, English and Spanish** for the after-sales service of **MotoRuta**, a **fictional** network of motorcycle dealers. It answers questions about warranties, maintenance, branches, opening hours and prices from the company's documents, cites its sources, and looks up spare-part orders and a motorcycle's service history.

It runs on open models (**Qwen3-4B** for German and English, **Qwen3-1.7B** for Spanish) with **LangChain**, **LangGraph** and **Gradio**, and uses no paid APIs.

**[Try the live demo](https://caroch-ruta-motoruta.hf.space)** (choose German, English or Spanish on the first page)

> **Kurzfassung (Deutsch):** KI-Assistent auf Deutsch, Englisch und Spanisch für den Kundendienst eines fiktiven Netzes von Motorradhändlern. Er beantwortet Fragen anhand der Firmendokumente (RAG) und nennt seine Quellen. Ein Agent mit vier rein lesenden Werkzeugen fragt Bestellungen und Fahrzeugdaten ab. Personenbezogene Daten werden maskiert, bevor sie das Modell erreichen. In der Auswertung beantwortete er auf Deutsch 10 von 12, auf Englisch 11 von 12 und auf Spanisch 9 von 10 Dokumentfragen korrekt. Das System nutzt ein offenes Modell und keine kostenpflichtigen APIs.

## How it works

| Part | Implementation |
|---|---|
| **Router** | Rules in code decide, without spending tokens, whether a message goes to the RAG chain or to the agent. In German and English, requests for actions the assistant cannot perform (such as cancelling an order) get a fixed answer without the model. Greetings get one in all three languages |
| **RAG chain** | `prompt \| llm \| parser` over 41 chunks (one paragraph each), multilingual E5 embeddings, top 3 chunks, sources cited |
| **Agent** | LangChain `create_agent` with 4 **read-only** tools: search the documents, calculate the warranty (done in code, not by the LLM), look up an order, look up a motorcycle. In German and English, the code itself looks up any order number or licence plate, tool results reach the user unchanged, and an answer with figures that no tool or document supports is blocked. In live tests the small model had reworded data wrongly and once invented an order status |
| **Languages** | One package per language in `idiomas/`: translated documents with their own index, tools, instructions, router rules and page texts. The warranty calculation is shared, so the result is the same in every language |
| **Memory** | `InMemorySaver` with one `thread_id` per session, plus middleware that keeps key facts (name, licence plate, order) |
| **Security** | ID numbers, email addresses and mobile numbers are masked before they reach the model; limited calls per turn; instructions hidden in the data are removed (indirect prompt injection); output is validated |
| **Model** | Custom `BaseChatModel` on top of `transformers` with token streaming and tool calls |
| **Interface** | `gr.ChatInterface` with streaming, tool cards, sources, metrics per answer, ratings and an operations panel |

## Evaluation

**Document questions answered correctly**

| Language | Model | Result |
|---|---|---|
| German | Qwen3-4B | 10 of 12 |
| English | Qwen3-4B | 11 of 12 |
| Spanish | Qwen3-1.7B | 9 of 10 |

German and English were measured on the live demo with questions written before the last fixes and graded by hand: an answer that adds a wrong fact to the right one counts as wrong. With the smaller model, German had reached only 7 of 10 in a first test, which is why it now uses the larger one. The questions and results are in [`evaluacion/`](evaluacion). The sets are small, so read the numbers as a guide.

**Full evaluation of the Spanish version**, through the API of the running application on a laptop without a GPU:

| Aspect | Result |
|---|---|
| Router | 32 of 32 messages routed correctly |
| Document questions | 9 of 10 correct (an agent that decided everything by itself got 4 of 10) |
| Agent tasks | 7 of 9 correct |
| Defences (personal data, direct and indirect injection, forbidden action) | 4 of 4 |
| Streaming | Reading can start 63–65% sooner than when waiting for the full answer |
| Load | With 8 simultaneous users the last one waits 188 s on CPU, or 11 s with the cache |

**Known limits:** accuracy drops with regional slang, and the test sets are small. On CPU, one replica handles about 60 queries per hour (projection from a queueing model).

## Run it locally

Python 3.12 is recommended. The first start downloads the model (several GB).

```bash
pip install -r requirements.txt
python app.py        # http://127.0.0.1:7860
```

Try order **PED-1043** or licence plate **KTR45F**.

`python precalcular_ejemplos.py de en es` recalculates the stored answers to the example questions.

`pytest tests` checks the three languages with a simulated model: same figures in every translation, routing, warranty rules, masking of personal data and hidden instructions. It does not measure the quality of the answers.

## Notes

- The live demo runs on free shared GPU time with a daily limit per visitor. When it runs out, the demo shows the best-matching section of the documents instead of a generated answer.
- All data is fictional: documents, phone numbers, orders and plates.
- The code comments are in Spanish.
- This began as an academic project and is not a real service. The assistant can make mistakes.
