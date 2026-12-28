# Week 3: semantic search and RAG

| Folder | What it does |
|---|---|
| `lab3_1_semantic_search` | Searches sentences taken from Wikipedia articles |
| `lab3_2_naive_rag` | Answers questions about a PDF from the closest chunks of text |
| `lab3_3_hybrid_rag` | Combines BM25 and TF-IDF search, has the model re-rank the results, then scores the answer |
| `project_personal_kb` | Command-line knowledge base for your own documents, stored in ChromaDB |

## Personal knowledge base

```bash
pip install -r requirements.txt
cd project_personal_kb
python kb.py ingest
python kb.py ask "What is hybrid retrieval?"
python kb.py ask "What is hybrid retrieval?" --source notes.pdf
python kb.py sources
```

Put your `.pdf`, `.txt` and `.md` files in `documents/` before running `ingest`.

## Limits

Search uses TF-IDF, which matches words and not meaning. I planned to use sentence-transformers, but
PyTorch wouldn't load on my machine, so a question that uses different words from the document can miss
the right passage.
