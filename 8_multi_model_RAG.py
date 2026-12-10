import json
import os
import time
from typing import List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.pdf import partition_pdf

# Load environment variables from .env (expects GROQ_API_KEY)
load_dotenv()

PDF_PATH = "/Users/akshatshrivastav/Documents/AI_engineer/MY_RAG_APPLICATION/docs/Attention_all_you_need.pdf"
PERSIST_DIR = "/Users/akshatshrivastav/Documents/AI_engineer/MY_RAG_APPLICATION/dbv2/chroma_db"

# Groq vision model and free local embedding model
VISION_MODEL = "qwen/qwen3.8-27b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Rate-limit and prompt size guardrails for Groq free-tier OTPM limits
MAX_OUTPUT_TOKENS = 600
SUMMARY_DELAY_SECONDS = 18
MAX_RAW_TEXT_PER_CHUNK = 1800
MAX_TABLE_HTML_PER_CHUNK = 1500
RETRIEVER_K = 2


def partition_document(file_path: str):
    """Extract elements (text, tables, images) from PDF using Unstructured."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF not found at: {file_path}")

    print(f"Partitioning document: {file_path}")
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
    )
    print(f"Extracted {len(elements)} elements")
    return elements


def create_chunks_by_title(elements):
    """Group parsed PDF elements into section-aware chunks."""
    print("Creating title-based chunks...")
    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500,
    )
    print(f"Created {len(chunks)} chunks")
    return chunks


def separate_content_types(chunk) -> dict:
    """Separate raw text, HTML tables, and base64 images from chunk metadata."""
    content_data = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)

            elif element_type == "Image":
                if hasattr(element.metadata, "image_base64"):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = list(set(content_data["types"]))
    return content_data


def create_ai_enhanced_summary(text: str, tables: List[str], images: List[str]) -> str:
    """Generate a concise, searchable summary for chunks containing tables and/or images."""
    try:
        llm = ChatGroq(
            model=VISION_MODEL,
            temperature=0,
            max_tokens=MAX_OUTPUT_TOKENS,
        )

        trimmed_text = text[:MAX_RAW_TEXT_PER_CHUNK]
        prompt_text = (
            "Create a concise, searchable summary for retrieval (stay under 450 words).\n\n"
            f"TEXT:\n{trimmed_text}\n\n"
        )
        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables[:2], start=1):
                prompt_text += f"Table {i}:\n{table[:MAX_TABLE_HTML_PER_CHUNK]}\n\n"

        prompt_text += (
            "Include:\n"
            "1. Key facts, numbers, and metrics\n"
            "2. Main topics and terms\n"
            "3. Visual/diagram takeaways (if images are attached)\n\n"
            "SEARCHABLE SUMMARY:"
        )

        message_content = [{"type": "text", "text": prompt_text}]

        for image_base64 in images[:3]:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])
        return response.content

    except Exception as e:
        print(f"  AI summary failed: {e}")
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


def summarise_chunks(chunks, delay_seconds: int = SUMMARY_DELAY_SECONDS) -> List[Document]:
    """Build LangChain Documents with AI-enhanced summaries and raw multimodal metadata."""
    print("Processing chunks...")
    langchain_documents: List[Document] = []
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks, start=1):
        print(f"  Processing chunk {i}/{total_chunks}")
        content_data = separate_content_types(chunk)
        print(
            f"    Types: {content_data['types']} | "
            f"Tables: {len(content_data['tables'])} | Images: {len(content_data['images'])}"
        )

        if content_data["tables"] or content_data["images"]:
            print("    Creating AI summary for mixed content...")
            enhanced_content = create_ai_enhanced_summary(
                content_data["text"],
                content_data["tables"],
                content_data["images"],
            )
            if delay_seconds > 0 and i < total_chunks:
                print(f"    Pausing {delay_seconds}s to respect Groq rate limits...")
                time.sleep(delay_seconds)
        else:
            enhanced_content = content_data["text"]

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps(
                    {
                        "raw_text": content_data["text"],
                        "tables_html": content_data["tables"],
                        "images_base64": content_data["images"],
                    }
                )
            },
        )
        langchain_documents.append(doc)

    print(f"Processed {len(langchain_documents)} chunks")
    return langchain_documents


def create_vector_store(documents: List[Document], persist_directory: str = PERSIST_DIR) -> Chroma:
    """Create and persist ChromaDB vector store using free local HuggingFace embeddings."""
    print(f"Creating local embeddings and storing in ChromaDB ({persist_directory})...")
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print("Vector store created successfully.")
    return vectorstore


def load_or_build_vector_store(
    pdf_path: str = PDF_PATH,
    persist_directory: str = PERSIST_DIR,
    force_rebuild: bool = False,
) -> Chroma:
    """Load existing ChromaDB index if non-empty, otherwise ingest the PDF."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if not force_rebuild and os.path.exists(persist_directory) and os.listdir(persist_directory):
        existing_db = Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model,
        )
        if existing_db._collection.count() > 0:
            print(f"Loading existing ChromaDB from {persist_directory}...")
            return existing_db

    elements = partition_document(pdf_path)
    chunks = create_chunks_by_title(elements)
    summarised_chunks = summarise_chunks(chunks)
    return create_vector_store(summarised_chunks, persist_directory=persist_directory)


def generate_final_answer(chunks: List[Document], query: str) -> str:
    """Answer user query using a compact prompt with retrieved text, tables, and images."""
    try:
        llm = ChatGroq(
            model=VISION_MODEL,
            temperature=0,
            max_tokens=MAX_OUTPUT_TOKENS,
        )

        prompt_text = (
            "Answer concisely and accurately from the context below.\n"
            'If insufficient information exists, reply: "I don\'t have enough information to answer that question based on the provided documents."\n\n'
            f"Question: {query}\n\n"
            "Context:\n"
        )
        for i, chunk in enumerate(chunks, start=1):
            prompt_text += f"[Doc {i}]\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"{raw_text[:MAX_RAW_TEXT_PER_CHUNK]}\n"

                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    for j, table in enumerate(tables_html[:2], start=1):
                        prompt_text += f"Table {j}: {table[:MAX_TABLE_HTML_PER_CHUNK]}\n"

            prompt_text += "\n"

        prompt_text += "Answer:"

        message_content = [{"type": "text", "text": prompt_text}]

        all_images = []
        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                all_images.extend(original_data.get("images_base64", []))

        for image_base64 in all_images[:3]:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])
        return response.content

    except Exception as e:
        print(f"Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Add it to your .env file or export it in your terminal."
        )

    db = load_or_build_vector_store(PDF_PATH, PERSIST_DIR)
    retriever = db.as_retriever(search_kwargs={"k": RETRIEVER_K})

    query = "How many attention heads does the Transformer use, and what is the dimension of each head?"
    print(f"\nQuery: {query}\n")

    retrieved_chunks = retriever.invoke(query)
    answer = generate_final_answer(retrieved_chunks, query)
    print("Final Answer:\n")
    print(answer)


if __name__ == "__main__":
    main()
