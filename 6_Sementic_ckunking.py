from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings

sample_text = (
    "NVIDIA founded in 1993 initially focused on graphics chips for gaming and workstations "
    "before expanding into parallel computing with CUDA. In 2011, NVIDIA acquired Icera, a "
    "company known for wireless modem technology, while continuing to scale GPU architectures "
    "for AI workloads. Meanwhile, a local dairy plant tracks milk crates on a conveyor belt "
    "using camera feeds and object detection. When a crate crosses the counting line, the edge "
    "device records the event and posts a summary to the backend database."
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# breakpoint_threshold_type options include "percentile",
# "standard_deviation", and "interquartile".
chunker = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=75,
)

chunks = chunker.split_text(sample_text)

print(f"Total semantic chunks: {len(chunks)}\n")
for idx, chunk in enumerate(chunks, start=1):
    print(f"--- Chunk {idx} (len={len(chunk)}) ---")
    print(chunk)