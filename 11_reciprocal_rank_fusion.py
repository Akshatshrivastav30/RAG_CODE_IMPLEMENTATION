import os
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel

load_dotenv()

# ──────────────────────────────────────────────────────────────────
# CONFIGURATION (100% Free/Local Stack: Groq + HuggingFace + Chroma)
# ──────────────────────────────────────────────────────────────────
PERSISTENT_DIRECTORY = "db/chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QUERY_LLM_MODEL = "openai/gpt-oss-120b"
ANSWER_LLM_MODEL = "openai/gpt-oss-120b"

RETRIEVER_K = 5
RRF_K = 60
FINAL_TOP_K = 4
MAX_QUERY_TOKENS = 300
MAX_ANSWER_TOKENS = 600


class QueryVariations(BaseModel):
    queries: List[str]


def build_vector_store(persist_directory: str = PERSISTENT_DIRECTORY) -> Chroma:
    """Load the persistent ChromaDB vector store with local HuggingFace embeddings."""
    if not os.path.exists(persist_directory) or not os.listdir(persist_directory):
        raise FileNotFoundError(
            f"ChromaDB directory '{persist_directory}' is missing or empty. "
            "Ingest your documents first before running retrieval."
        )

    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_metadata={"hnsw:space": "cosine"},
    )


def generate_multi_queries(
    original_query: str,
    llm: ChatGroq,
    num_variations: int = 3,
    include_original: bool = True,
) -> List[str]:
    """Generate query variations using json_schema structured output with text fallback."""
    structured_llm = llm.with_structured_output(
        QueryVariations,
        method="json_schema",
    )

    prompt = (
        f"Generate {num_variations} distinct search queries to retrieve relevant documents "
        "for the user question below. Cover synonyms, business/technical terms, and alternate angles.\n\n"
        f"Original query: {original_query}"
    )

    variations: List[str] = []
    try:
        response = structured_llm.invoke(prompt)
        variations = [q.strip() for q in (response.queries or []) if q and q.strip()]
    except Exception as exc:
        print(f"Structured output unavailable ({exc}); falling back to plain text parsing...")
        fallback_prompt = ChatPromptTemplate.from_template(
            "Generate {num_variations} distinct search queries for the question below. "
            "Return ONLY one query per line without numbering or extra text.\n\n"
            "Question: {question}"
        )
        raw_text = (fallback_prompt | llm | StrOutputParser()).invoke(
            {"num_variations": num_variations, "question": original_query}
        )
        variations = [
            line.strip().lstrip("-*•0123456789. ").strip()
            for line in raw_text.splitlines()
            if line.strip()
        ]

    # Combine original query (optional) + unique variations while preserving order
    combined: List[str] = []
    seen = set()
    seed_queries = ([original_query] + variations) if include_original else variations

    for q in seed_queries:
        normalized = " ".join(q.lower().split())
        if normalized and normalized not in seen:
            seen.add(normalized)
            combined.append(q)

    return combined or [original_query]


def retrieve_per_query(
    queries: List[str],
    db: Chroma,
    k: int = RETRIEVER_K,
) -> List[List[Document]]:
    """Run vector similarity search for each query and return per-query ranked lists."""
    retriever = db.as_retriever(search_kwargs={"k": k})
    all_results: List[List[Document]] = []

    for i, query in enumerate(queries, start=1):
        print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")
        docs = retriever.invoke(query)
        all_results.append(docs)
        print(f"Retrieved {len(docs)} documents:\n")

        for j, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown")
            print(f"  Rank {j} [source={source}]: {doc.page_content[:150]}...")

        print("-" * 50)

    return all_results


def reciprocal_rank_fusion(
    results_lists: List[List[Document]],
    rrf_k: int = RRF_K,
) -> List[Tuple[Document, float]]:
    """Fuse multiple ranked Document lists using Reciprocal Rank Fusion (RRF)."""
    fused_scores = {}
    doc_lookup = {}

    for docs in results_lists:
        for rank, doc in enumerate(docs, start=1):
            # Deduplicate by chunk content (and source/page if present in metadata)
            meta_key = (
                doc.metadata.get("source", ""),
                doc.metadata.get("page", ""),
            )
            doc_key = (doc.page_content, meta_key)

            if doc_key not in doc_lookup:
                doc_lookup[doc_key] = doc
                fused_scores[doc_key] = 0.0

            fused_scores[doc_key] += 1.0 / (rrf_k + rank)

    ranked_items = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    return [(doc_lookup[key], score) for key, score in ranked_items]


def generate_answer_from_fused_docs(
    fused_docs: List[Tuple[Document, float]],
    question: str,
    llm: ChatGroq,
) -> str:
    """Generate a grounded answer from the top fused documents."""
    if not fused_docs:
        return "I don't have enough information to answer that question based on the provided documents."

    context_blocks = []
    for idx, (doc, score) in enumerate(fused_docs, start=1):
        source = doc.metadata.get("source", "unknown")
        context_blocks.append(
            f"[Chunk {idx} | RRF={score:.6f} | source={source}]\n{doc.page_content}"
        )

    context_text = "\n\n".join(context_blocks)
    prompt = ChatPromptTemplate.from_template(
        "Answer the user's question clearly and accurately using ONLY the context below.\n"
        'If the context does not contain enough information, say: '
        '"I don\'t have enough information to answer that question based on the provided documents."\n\n'
        "Context:\n{context}\n\n"
        "Question: {question}\n\n"
        "Answer:"
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context_text, "question": question})


def main() -> None:
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Add it to your .env file before running."
        )

    original_query = "How does Tesla make money?"
    print(f"Original Query: {original_query}\n")

    db = build_vector_store(PERSISTENT_DIRECTORY)
    query_llm = ChatGroq(
        model=QUERY_LLM_MODEL,
        temperature=0.3,
        max_tokens=MAX_QUERY_TOKENS,
    )

    # Step 1: Generate query variations (including original query, deduplicated)
    queries_to_run = generate_multi_queries(
        original_query=original_query,
        llm=query_llm,
        num_variations=3,
        include_original=True,
    )
    print("Queries Used for Retrieval:")
    for i, q in enumerate(queries_to_run, start=1):
        print(f"  {i}. {q}")

    print("\n" + "=" * 60)

    # Step 2: Retrieve ranked chunks per query
    all_retrieval_results = retrieve_per_query(
        queries=queries_to_run,
        db=db,
        k=RETRIEVER_K,
    )

    # Step 3: Fuse ranked lists via Reciprocal Rank Fusion (RRF)
    fused_results = reciprocal_rank_fusion(all_retrieval_results, rrf_k=RRF_K)
    top_fused_docs = fused_results[:FINAL_TOP_K]

    print("\n" + "=" * 60)
    print(f"Top {len(top_fused_docs)} Fused Documents (RRF, k={RRF_K}):\n")
    for rank, (doc, score) in enumerate(top_fused_docs, start=1):
        print(f"  #{rank} | RRF Score: {score:.6f}")
        print(f"      {doc.page_content[:180]}...\n")

    # Step 4: Generate final answer from top fused chunks
    answer_llm = ChatGroq(
        model=ANSWER_LLM_MODEL,
        temperature=0,
        max_tokens=MAX_ANSWER_TOKENS,
    )
    answer = generate_answer_from_fused_docs(
        fused_docs=top_fused_docs,
        question=original_query,
        llm=answer_llm,
    )

    print("=" * 60)
    print("Final Answer:\n")
    print(answer)
    print("\nMulti-Query Retrieval + RRF Complete!")


if __name__ == "__main__":
    main()