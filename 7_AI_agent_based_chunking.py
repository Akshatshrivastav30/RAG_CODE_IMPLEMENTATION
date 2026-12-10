from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()



class ChunkItem(BaseModel):
    topic: str = Field(description="Short title describing the single topic of this chunk.")
    summary: str = Field(description="One-sentence summary of the key takeaway.")
    content: str = Field(
        description=(
            "Self-contained chunk text preserving full context and resolving pronouns "
            "like 'it' or 'that company' where helpful."
        )
    )


class ChunkingResult(BaseModel):
    chunks: list[ChunkItem] = Field(
        description="Ordered list of coherent, self-contained chunks from the source text."
    )


source_text = (
    "NVIDIA founded in 1993 initially focused on graphics chips for gaming and workstations "
    "before expanding into parallel computing with CUDA. In 2011, NVIDIA acquired Icera, a "
    "company known for baseband and wireless modem technology. Meanwhile, an edge vision "
    "pipeline on Raspberry Pi 5 with a Hailo-8L accelerator counts milk crates in real time. "
    "When a crate crosses the line, the device sends an event to a Django REST API backed by "
    "PostgreSQL."
)

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
structured_llm = llm.with_structured_output(ChunkingResult)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You split documents into clean, topically focused chunks for RAG retrieval. "
        "Do not invent facts not present in the text. Keep related sentences together "
        "and separate distinct topics.",
    ),
    ("human", "Split the following text into chunks:\n\n{text}"),
])

chain = prompt | structured_llm
result: ChunkingResult = chain.invoke({"text": source_text})

# Convert to LangChain Document objects ready for embeddings / Chroma
rag_docs = [
    Document(
        page_content=item.content,
        metadata={"topic": item.topic, "summary": item.summary},
    )
    for item in result.chunks
]

for idx, doc in enumerate(rag_docs, start=1):
    print(f"--- Chunk {idx} | metadata={doc.metadata} ---")
    print(doc.page_content)