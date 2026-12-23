# Medical RAG Chatbot (fully local)

A research assistant that answers medical and biology questions from PDF textbooks, using a local language model, and prints the passages each answer came from. Everything runs offline on an 8 GB laptop with no GPU: no cloud API and no API keys.

> **Status:** learning project. The pipeline works end to end. An evaluation harness is the next step, so this README reports single-run observations, not benchmark scores.

## What it does

1. **Builds a search index** from the PDFs in `data/`: extracts the text, splits it into chunks, removes duplicate chunks, turns each chunk into a vector, and saves a FAISS index.
2. **Answers a question** by finding the six most relevant passages, sending them to a local LLM with a prompt that says to answer only from those passages (or say it does not know), and printing the answer with its sources.

```mermaid
flowchart LR
  subgraph Build["Build the index: create_memory_for_llm.py"]
    A[PDFs in data/] --> B[Extract text with PyPDFLoader]
    B --> C[Split: 500 chars, 50 overlap]
    C --> D[Remove exact duplicates]
    D --> E[Embed with MiniLM in batches of 5,000]
    E --> F[(FAISS index)]
  end
  subgraph Ask["Ask a question: connect_memory_to_ai.py"]
    Q[Question] --> R[Embed with MiniLM]
    R --> S[MMR search: 6 passages]
    F --> S
    S --> T[Prompt: answer only from context]
    T --> U[Local LLM via Ollama]
    U --> V[Answer and sources]
  end
```

**Two models, two jobs.** The embedding model (`all-MiniLM-L6-v2`) turns text into vectors for search. The generative model (a 4B Qwen model in Ollama) writes the answer. Swapping the LLM needs no rebuild; changing the embedding model, chunk size or source PDFs does.

## Tech stack

Python 3.12 · Pipenv · LangChain 1.x (`langchain-classic`, `langchain-community`, `langchain-core`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-ollama`) · sentence-transformers · FAISS (CPU) · pypdf · Ollama

## Setup

The commands below are for Windows PowerShell.

1. Install [Python 3.12](https://www.python.org/), Pipenv (`python -m pip install pipenv`) and [Ollama](https://ollama.com/).
2. Install the project's packages:
   ```powershell
   python -m pipenv install
   ```
3. Get a local model. Any Ollama chat model works; for example:
   ```powershell
   ollama pull qwen3:4b
   ```
   Then set `model=` in `connect_memory_to_ai.py` to that name. (I use `qwen-heretic`, a community fine-tune of Qwen3.5-4B imported into Ollama as a 4-bit GGUF, 3.0 GB in memory.)
4. Put your own PDFs in `data/`. **No books are included in this repository.** For an openly licensed corpus, [OpenStax](https://openstax.org/) offers free PDFs such as *Biology 2e*, *Microbiology* and *Anatomy and Physiology 2e* under CC BY.
5. Build the index (about 50 chunks per second on a laptop CPU):
   ```powershell
   python -m pipenv run python .\create_memory_for_llm.py
   ```
6. Ask a question:
   ```powershell
   python -m pipenv run python .\connect_memory_to_ai.py
   ```

Loading the index uses `allow_dangerous_deserialization=True` because `index.pkl` is a Python pickle. Only load an index you built yourself.

## Current configuration

| Setting | Value |
|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, CPU, normalized |
| Chunking | `RecursiveCharacterTextSplitter`, `chunk_size=500`, `chunk_overlap=50` |
| Deduplication | Exact match on stripped chunk text; first copy kept |
| Vector store | FAISS, saved to `vectorstore/db_faiss` |
| Retrieval | MMR, `k=6`, `fetch_k=300` |
| Chain | `RetrievalQA`, `chain_type="stuff"`, sources returned |
| LLM | Ollama, `temperature=0.5`, `reasoning=True` (thinking on) |
| Context window | 4,096 tokens; six chunks use about 1,000 |

My private test corpus is five textbooks: a medical encyclopedia, plus books on pharmacology, biochemistry, microbiology and cell biology. Without deduplication they produce 374,721 chunks; after it, 47,113.

## What broke and how I fixed it

| Problem | Cause | Fix |
|---|---|---|
| Tutorial code needed a cloud API token | It used `HuggingFaceEndpoint` | Switched to `ChatOllama` and a local model |
| `RetrievalQA` import failed | LangChain 1.x moved the legacy chains | Import from `langchain_classic.chains` |
| Answers cited only the encyclopedia | The new textbooks were never indexed | Rebuilt the index (about 2 hours on CPU) |
| One paragraph filled every retrieval slot | One PDF repeats the same text across many pages | MMR retrieval, then duplicate removal at ingestion: 87% of chunks were duplicates (374,721 to 47,113) |
| Embedding everything at once risked running out of RAM | All vectors were held in memory together | Embed in batches of 5,000 with a progress line |
| Very slow or blank answers | With thinking on, the model wrote 1,326 hidden reasoning tokens for a 4-token answer (151 s) | Turning thinking off gave 111 tokens in 13 s. The blank answers are most likely a full context window; not yet confirmed |
| Same prompt gave a grounded answer once and a made-up one the next | Sampling at `temperature=0.5` | Moving to `temperature=0` is planned |

## Observations

**Thinking mode decides whether the model stays inside its sources.** Same two-part question, same six passages, one run each:

| | Thinking off | Thinking on |
|---|---|---|
| Answer | A fact from the model's own memory, with a wrong explanation | "I do not know" based on the context |
| Grounded in the passages | No | Yes |
| Tokens generated | 237 | 1,440 |
| Time | 36 s | 171 s |

With thinking on, the model's reasoning showed that it knew the answer, saw that the passages did not contain it, and declined to use it. That is the behavior a medical assistant needs, at about five times the cost. The evaluation harness will settle the choice with scores instead of single runs.

**Retrieval, not the model, limits answer quality.** A question about why beta-lactam antibiotics fail against *Mycoplasma* never retrieved a passage stating that *Mycoplasma* has no cell wall, at `k=3` or `k=6`, with or without MMR, before or after deduplication.

**Laptop performance** (Ryzen 7 4700U, 8 GB RAM, CPU only): 7 to 9 tokens per second generation; about 50 chunks per second when building the index.

## Known limitations

- Text only: `PyPDFLoader` drops figures, so questions that depend on a diagram or graph cannot be answered.
- Page numbers in citations are unreliable for PDFs that repeat text across pages.
- Some facts that are likely in the books are not retrieved (see above).
- `connect_memory_to_ai.py` still ends with a debug block that sends the prompt a second time and prints the raw reply and Ollama statistics. It doubles the wait and will be removed.

## Roadmap

- [x] PDF ingestion, chunking, duplicate removal, batched embedding
- [x] FAISS retrieval with MMR
- [x] Local generation with printed sources
- [ ] Evaluation harness: multiple-choice questions scored with retrieval and without it (closed book)
- [ ] Decide thinking on or off, and set `temperature=0`, from harness scores
- [ ] Retrieval improvements, one at a time with before-and-after scores: larger chunks, hybrid keyword and vector search, a reranker
- [ ] Flag answer sentences that no retrieved passage supports
- [ ] Ingestion report: duplicates removed, empty pages, chunks per book, text cleanup
- [ ] Public demo index built from openly licensed books
- [ ] Later: FastAPI backend and a chat interface

## Disclaimer

This is a learning project, not a medical device. Do not use its answers for diagnosis or treatment.
