# practice_rag — practice project (archived)

My first RAG experiments: load PDFs, split, embed into Qdrant, ask questions from the
command line. Kept for reference and learning; **not maintained**.

The real project is [`../rag_workbench`](../rag_workbench): users, knowledge bases,
sync, multi-query retrieval with re-ranking, conversations and a UI.

## What is here

```
src/rag_app/
  loaders/       PDF loaders (pymupdf, pypdf)
  splitters/     recursive (characters) and token splitters
  embedders/     Hugging Face and Ollama embedders
  vectorstores/  Qdrant
  llms/          Ollama chat model
  ingest/        load -> split -> embed -> store pipeline
  rag/           retrieval + answer chain
  prompts/       RAG prompt
  cli.py         command-line entry point
docker-compose.yml   Qdrant on port 6333
requirements.txt
```

## Running it (optional)

```bash
cd practice_rag
docker compose up -d                      # Qdrant
pip install -r requirements.txt
PYTHONPATH=src python -m rag_app.cli --help
```

Sample PDFs go in `practice_rag/data/pdfs/` (not committed).
