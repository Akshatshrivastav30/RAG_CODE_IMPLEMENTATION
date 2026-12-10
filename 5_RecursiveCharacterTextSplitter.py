from langchain_text_splitters import RecursiveCharacterTextSplitter

sample_text = (
    "NVIDIA founded in 1993 initially focused on graphics chips for gaming and workstations "
    "before expanding into parallel computing with CUDA. In 2011, NVIDIA acquired Icera, a "
    "company known for baseband and wireless modem technology, while continuing to scale GPU "
    "architectures for data centers, AI training, and inference workloads across cloud and edge "
    "environments. Engineers tuning retrieval pipelines often test how chunk size and overlap affect "
    "recall when facts span multiple sentences."
)

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", " ", ""],
    chunk_size=180,
    chunk_overlap=35,
    length_function=len,
)

chunks = splitter.split_text(sample_text)

print(f"Total chunks: {len(chunks)}\n")
for idx, chunk in enumerate(chunks, start=1):
    print(f"--- Chunk {idx} (len={len(chunk)}) ---")
    print(chunk)