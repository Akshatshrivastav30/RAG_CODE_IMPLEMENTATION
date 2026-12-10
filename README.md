# Progressive RAG Pipeline & Advanced Retrieval Techniques

A hands-on, modular collection of **Retrieval-Augmented Generation (RAG)** pipelines built progressively from basic document ingestion to multi-stage retrieval, query expansion, rank fusion, hybrid search, and neural reranking.

Built with **LangChain**, **ChromaDB**, **Local HuggingFace Embeddings (`all-MiniLM-L6-v2`)**, **Groq LLMs (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `llama-3.1-8b-instant`)**, **BM25 (`rank-bm25`)**, and **Cohere Rerank**[cite: 7].

---

## Architecture Progression

```text
Documents (TXT / PDF: Text, Tables, Images)
   │
   ▼
[1. Chunking & Ingestion] ──► Character / Recursive / Semantic / Agentic / Multimodal
   │
   ▼
[2. Vector Indexing]       ──► ChromaDB (Cosine Similarity + all-MiniLM-L6-v2)
   │
   ▼
[3. First-Stage Retrieval] ──► Top-k | Score Threshold | MMR | Multi-Query + RRF | Hybrid (BM25 + Dense)
   │
   ▼
[4. Second-Stage Rerank]   ──► Cohere Rerank (Cross-Encoder Relevance Scoring)
   │
   ▼
[5. Answer Synthesis]      ──► Grounded & History-Aware Generation via Groq LLMs
```[cite: 7]

---

## Repository Structure & File Guide

### 1. Core Ingestion, Retrieval & Generation
| File | Description | Key Concepts |
| :--- | :--- | :--- |
| `ingetion_pipeline.py` | Loads raw source documents from `docs/`, splits them into chunks, generates local embeddings, and persists vectors into ChromaDB (`db/chroma_db`). | Document loaders, text splitting, `HuggingFaceEmbeddings`, persistent `Chroma` storage |
| `Retrieval_pipeline.py` | Connects to the persisted ChromaDB store and retrieves the top-$k$ semantically similar document chunks for a given user query. | Vector similarity search, `as_retriever()`, cosine distance |
| `3_answer_generation.py` | Combines retrieved chunks with the user's question into a grounded prompt so the LLM answers strictly from retrieved context. | Context injection, prompt grounding, hallucination mitigation |
| `4_history_aware_generation.py` | Adds conversational memory by rewriting follow-up questions (resolving pronouns/references) into standalone search queries before retrieval. | Chat history, standalone query condensation, multi-turn RAG[cite: 7]

### 2. Chunking Strategies
| File | Description | Key Concepts |
| :--- | :--- | :--- |
| `5_RecursiveCharacterTextSplitter.py` | Splits documents hierarchically across paragraph, line, and sentence boundaries with configurable chunk overlap to preserve cross-boundary context. | `RecursiveCharacterTextSplitter`, `chunk_size`, `chunk_overlap` |
| `6_Sementic_ckunking.py` | Splits text based on embedding similarity shifts between consecutive sentences rather than fixed character counts. | `SemanticChunker`, cosine breakpoint thresholds, topic-boundary detection |
| `7_AI_agent_based_chunking.py` | Uses an LLM to group sentences into self-contained, proposition-level semantic chunks dynamically. | Agentic chunking, LLM-guided proposition grouping |
| `8_multi_model_RAG.py` | Extracts text, tables, and images from PDFs, summarizes multimodal elements for vector indexing (`dbv2/`), and passes raw multimodal payloads to a vision-capable LLM. | Multimodal PDF parsing, table/image summarization, `metadata["original_content"]`[cite: 7]

### 3. Advanced Retrieval & Reranking
| File | Description | Key Concepts |
| :--- | :--- | :--- |
| `9_retrieval_methods.py` | Compares foundational vector retrieval modes: **Basic Similarity Search** (`top-k`), **Similarity with Score Threshold** (abstaining on weak matches), and **Maximal Marginal Relevance (MMR)** (`fetch_k` & `lambda_mult` diversity trade-off). | Precision vs. recall cutoffs, redundancy reduction, `lambda_mult` tuning |
| `10_multi_query_retrieval.py` | Uses a Groq LLM with Pydantic `json_schema` structured output to rewrite the user query into multiple semantic angles and runs parallel searches for higher recall. | Query expansion, `with_structured_output(..., method="json_schema")`, multi-angle recall |
| `11_reciprocal_rank_fusion.py` | Implements **Reciprocal Rank Fusion (RRF)** ($\sum \frac{1}{k + \text{rank}}, k=60$) to merge multiple ranked result lists into a single consensus ranking without needing score normalization. | Rank aggregation, smoothing constant $k=60$, cross-query consensus |
| `12_hybrid_search.py` | Combines sparse lexical keyword retrieval (**BM25**) with dense semantic retrieval (**ChromaDB**) via `EnsembleRetriever` to capture both exact identifiers and conceptual paraphrases. | Sparse vs. dense search, `BM25Retriever`, `EnsembleRetriever`, weighted fusion |
| `13_hybrid_cohere_rerank.py` | Two-stage retrieval pipeline: fetches a broad candidate pool using Hybrid Search (Dense + BM25) and reranks candidates against the original query with **Cohere Rerank** before answer generation. | Two-stage retrieval, bi-encoder vs. reranker precision filtering, `CohereRerank`[cite: 7]

### 4. Supporting Directories
* `docs/` — Input source documents used for ingestion and retrieval experiments
* `db/` & `dbv2/` — Local persisted ChromaDB vector stores (excluded from Git via `.gitignore`)[cite: 7]

---

## Tech Stack

* **Orchestration:** LangChain (`langchain-core`, `langchain-community`, `langchain-classic`)
* **Vector Database:** ChromaDB (`langchain-chroma`, cosine similarity space)
* **Embeddings:** Local HuggingFace `sentence-transformers/all-MiniLM-L6-v2`
* **LLMs:** Groq API (`ChatGroq` with `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `llama-3.1-8b-instant`)
* **Sparse Retrieval & Reranking:** `rank-bm25` (`BM25Retriever`) & Cohere Rerank (`langchain-cohere`)[cite: 7]

---

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/MY_RAG_APPLICATION.git
   cd MY_RAG_APPLICATION
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your API keys:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   COHERE_API_KEY=your_cohere_api_key_here
   ```

4. **Ingest documents and run retrieval scripts:**
   ```bash
   # Build the local ChromaDB vector store first
   python ingetion_pipeline.py

   # Run retrieval, hybrid search, or reranking modules
   python 10_multi_query_retrieval.py
   python 12_hybrid_search.py
   python 13_hybrid_cohere_rerank.py
   ```[cite: 7]
