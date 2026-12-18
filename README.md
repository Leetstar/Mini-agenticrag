1) Ingestion.py
   
   ```bash
   python data/documents/faiss_index/ingestion.py
   ```
Output:
```bash
Looking for TXT files in: C:\Users\HP\Downloads\Mini-AgenticRAG\data\documents
TXT files found: 3
Documents loaded: 3
Chunks created: 3
Loading embedding model...
Creating FAISS vector database...

Ingestion completed successfully!
Documents loaded: 3
Chunks created: 3
FAISS index saved at: C:\Users\HP\Downloads\Mini-AgenticRAG\data\documents\faiss_index
Chunks saved at: C:\Users\HP\Downloads\Mini-AgenticRAG\data\chunks.jsonl
```
2) Retrieval.py
    ```bash
   python data/documents/faiss_index/retrieval.py
   ```
    Output:

 ```bash
 Initializing Hybrid Retriever...
Chunks loaded: 3
Loading embedding model...
Loading FAISS index...
FAISS index loaded successfully.
Initializing BM25...
Loading Cross-Encoder model...
config.json: 100%|█████████████████████████████████████████████████████████| 787/787 [00:00<?, ?B/s]
C:\Users\HP\Downloads\Mini-AgenticRAG\Lib\site-packages\huggingface_hub\file_download.py:143: UserWarning: `huggingface_hub` cache-system uses symlinks by default to efficiently store duplicated files but your machine does not support them in C:\Users\HP\.cache\huggingface\hub\models--cross-encoder--ms-marco-TinyBERT-L-2-v2. Caching files will still work but in a degraded version that might require more space on your disk. This warning can be disabled by setting the `HF_HUB_DISABLE_SYMLINKS_WARNING` environment variable. For more details, see https://huggingface.co/docs/huggingface_hub/how-to-cache#limitations.
To support symlinks on Windows, you either need to activate Developer Mode or to run Python as an administrator. In order to activate developer mode, see this article: https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development
  warnings.warn(message)
model.safetensors: 100%|███████████████████████████████████████| 17.6M/17.6M [00:06<00:00, 2.59MB/s]
tokenizer_config.json: 1.33kB [00:00, ?B/s]
vocab.txt: 232kB [00:00, 3.55MB/s]
tokenizer.json: 711kB [00:00, 6.26MB/s]
special_tokens_map.json: 100%|█████████████████████████████████████████████| 132/132 [00:00<?, ?B/s]
Hybrid Retriever initialized successfully!
Reranking 3 candidates...
========== RETRIEVAL RESULTS ==========

Result 1
Source: rag.txt
Score: 9.340349197387695
Content:
Retrieval Augmented Generation

RAG combines information retrieval with
large language model generation.

The retrieval component searches a knowledge base.

The generation component uses retrieved context
to produce grounded answers.

Hybrid search combines semantic search
and keyword-based search.

Result 2
Source: vector_database.txt
Score: -7.530850410461426
Content:
Vector Databases

FAISS is a library for efficient similarity search.

BM25 is a keyword-based ranking algorithm.

Reciprocal Rank Fusion combines multiple
ranked retrieval results.

Cross-Encoder reranking evaluates the relevance
between a query and retrieved document.

Result 3
Source: agents.txt
Score: -11.25278091430664
Content:
AI Agents

An AI agent is a system that uses a language model
to reason, plan and perform actions.

ReAct combines reasoning and acting.

Agent memory allows an AI system to retain
information from previous interactions.

========== RETRIEVAL COMPLETED ==========
```

3)answer.py
```bash
 python data/documents/faiss_index/answer.py
```

Output:
```bash
Environment file: C:\Users\HP\Downloads\Mini-AgenticRAG\data\documents\faiss_index\.env
File exists: True
Initializing RAG Answerer...
Initializing Hybrid Retriever...
Chunks loaded: 3
Loading embedding model...
Loading FAISS index...
FAISS index loaded successfully.
Initializing BM25...
Loading Cross-Encoder model...
Hybrid Retriever initialized successfully!
RAG Answerer initialized successfully!

Retrieving relevant documents...
Reranking 3 candidates...
Generating answer using Groq LLM...

========== FINAL ANSWER ==========
Retrieval‑Augmented Generation (RAG) is a technique that combines two parts:

1. **Retrieval** – a component searches a knowledge base to find relevant information.  
2. **Generation** – a large language model then uses the retrieved material as context to produce answers that are grounded in real data.

By linking retrieval with generation, RAG helps the model give more accurate and fact‑based responses. [S1]

========== SOURCES ==========
S1: rag (rag.txt)
S2: vector_database (vector_database.txt)
S3: agents (agents.txt)

========== RAG COMPLETED ==========
```
