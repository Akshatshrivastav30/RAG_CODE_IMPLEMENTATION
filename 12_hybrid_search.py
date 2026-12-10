from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# ──────────────────────────────────────────────────────────────────
# SETUP: Create our sample company data
# ──────────────────────────────────────────────────────────────────
chunks = [
    "Microsoft acquired GitHub for 7.5 billion dollars in 2018.",
    "Tesla Cybertruck production ramp begins in 2024.",
    "Google is a large technology company with global operations.",
    "Tesla reported strong quarterly results. Tesla continues to lead in electric vehicles. Tesla announced new manufacturing facilities.",
    "SpaceX develops Starship rockets for Mars missions.",
    "The tech giant acquired the code repository platform for software development.",
    "NVIDIA designs Starship architecture for their new GPUs.",
    "Tesla Tesla Tesla financial quarterly results improved significantly.",
    "Cybertruck reservations exceeded company expectations.",
    "Microsoft is a large technology company with global operations.",
    "Apple announced new iPhone features for developers.",
    "The apple orchard harvest was excellent this year.",
    "Python programming language is widely used in AI.",
    "The python snake can grow up to 20 feet long.",
    "Java coffee beans are imported from Indonesia.",
    "Java programming requires understanding of object-oriented concepts.",
    "Orange juice sales increased during winter months.",
    "Orange County reported new housing developments.",
]

# Convert to Document objects for LangChain
documents = [
    Document(page_content=chunk, metadata={"source": f"chunk_{i}"})
    for i, chunk in enumerate(chunks)
]

print("Sample Data:")
for i, chunk in enumerate(chunks, 1):
    print(f"{i}. {chunk}")

print("\n" + "=" * 80)

# ──────────────────────────────────────────────────────────────────
# 1. Vector Retriever (Semantic Search / Dense Retrieval)
# ──────────────────────────────────────────────────────────────────
print("Setting up Vector Retriever...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_metadata={"hnsw:space": "cosine"},
)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

# Test semantic search
test_query = "space exploration company"  # works in vector search, misses in keyword search
print(f"\nTesting Vector Retriever: '{test_query}'")
for doc in vector_retriever.invoke(test_query):
    print(f"Found: {doc.page_content}")

# ──────────────────────────────────────────────────────────────────
# 2. BM25 Retriever (Keyword Search / Sparse Retrieval)
# ──────────────────────────────────────────────────────────────────
print("\nSetting up BM25 Retriever...")
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

# Test exact keyword matching
test_query = "Cybertruck"
print(f"\nTesting BM25 Retriever: '{test_query}'")
for doc in bm25_retriever.invoke(test_query):
    print(f"Found: {doc.page_content}")

# ──────────────────────────────────────────────────────────────────
# 3. Hybrid Retriever (Combination via EnsembleRetriever)
# ──────────────────────────────────────────────────────────────────
print("\nSetting up Hybrid Retriever...")
hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.7, 0.3],  # 70% vector search, 30% keyword search
)
print("Setup complete!\n")

# Query 1: Mixed semantic and exact terms
test_query = "purchase cost 7.5 billion"
print(f"Query 1: '{test_query}'")
retrieved_chunks = hybrid_retriever.invoke(test_query)
for i, doc in enumerate(retrieved_chunks, 1):
    print(f"{i}. {doc.page_content}")
print(
    "\nQuery 1 shows how hybrid finds exact financial info using both semantic understanding and keyword matching.\n"
)

# Query 2: Semantic concept + specific product name
test_query = "electric vehicle manufacturing Cybertruck"
print(f"Query 2: '{test_query}'")
retrieved_chunks = hybrid_retriever.invoke(test_query)
for i, doc in enumerate(retrieved_chunks, 1):
    print(f"{i}. {doc.page_content}")
print(
    "\nQuery 2 demonstrates combining product-specific terms with broader concepts.\n"
)

# Query 3: Where neither alone would be perfect
test_query = "company performance Tesla"
print(f"Query 3: '{test_query}'")
retrieved_chunks = hybrid_retriever.invoke(test_query)
for i, doc in enumerate(retrieved_chunks, 1):
    print(f"{i}. {doc.page_content}")
print(
    "\nQuery 3 shows how hybrid handles mixed semantic/keyword queries better than either approach alone.\n"
)

# ──────────────────────────────────────────────────────────────────
# 4. Generate Final Answer with ChatGroq
# ──────────────────────────────────────────────────────────────────
combined_input = f"""Based on the following documents, please answer this question: {test_query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in retrieved_chunks])}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),
]

result = model.invoke(messages)

print("--- Generated Response ---")
print("Content only:")
print(result.content)
