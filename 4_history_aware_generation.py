import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(BASE_DIR, "db", "chroma_db")

TOP_K = 6                 # chunks finally sent to the LLM
FETCH_K = 15              # candidates pulled from Chroma before filtering
MAX_HISTORY_TURNS = 3     # how many past Q/A pairs the rewriter sees
ANSWER_SNIPPET_CHARS = 300
DEBUG = False             # True = print full retrieved chunks

NO_INFO = "I don't have enough information to answer that question based on the provided documents."

# ---------------------------------------------------------------------------
# Models / DB
# ---------------------------------------------------------------------------
# Must match the embedding model used in your ingestion pipeline
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"},
    # collection_name="...",  # set this if you used a custom name at ingestion
)
retriever = db.as_retriever(search_kwargs={"k": FETCH_K})

model = ChatGroq(
    model="openai/gpt-oss-20b",   # or "openai/gpt-oss-120b" for a stronger rewriter
    temperature=0,
)

# Stored as (question, answer) tuples
chat_history = []

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
REWRITE_SYSTEM = (
    "You rewrite follow-up questions into standalone search questions.\n"
    "RULES:\n"
    "- Replace pronouns and phrases like 'it', 'they', 'that company', 'this', 'he', 'she' "
    "with the specific name taken from the conversation, INCLUDING names that appear "
    "in the assistant's previous answers.\n"
    "- Keep enough context (company, product, topic) from the conversation that the question "
    "is searchable on its own. Do not just swap the pronoun; include the full subject.\n"
    "- If the follow-up is already self-contained, return it unchanged.\n"
    "- Do NOT answer the question and do NOT add facts beyond names found in the conversation.\n"
    "- Output ONLY the rewritten question, with no prefix or explanation.\n\n"
    "Example 1:\n"
    "Conversation:\n"
    "User: What was NVIDIA's first graphics accelerator called?\n"
    "Assistant: The NV1.\n"
    "Follow-up: when was it released\n"
    "Output: When was NVIDIA's first graphics accelerator, the NV1, released?\n\n"
    "Example 2:\n"
    "Conversation:\n"
    "User: Which company did NVIDIA acquire to enter the mobile market?\n"
    "Assistant: NVIDIA acquired Icera.\n"
    "Follow-up: how did that company help them\n"
    "Output: How did Icera help NVIDIA enter the mobile market?"
)

ANSWER_SYSTEM = (
    "You answer questions strictly using the provided documents. "
    "Use only information found in the documents, even if you know the answer from elsewhere. "
    f"If the documents do not contain the answer, reply exactly: {NO_INFO}"
)


# ---------------------------------------------------------------------------
# Step 1: rewrite follow-up into a standalone question
# ---------------------------------------------------------------------------
def rewrite_question(user_question):
    recent = chat_history[-MAX_HISTORY_TURNS:]
    if not recent:
        return user_question

    transcript = "\n".join(
        f"User: {q}\nAssistant: {a[:ANSWER_SNIPPET_CHARS]}" for q, a in recent
    )

    messages = [
        SystemMessage(content=REWRITE_SYSTEM),
        HumanMessage(
            content=f"Conversation:\n{transcript}\n\nFollow-up: {user_question}\nOutput:"
        ),
    ]

    try:
        text = model.invoke(messages).content.strip()
    except Exception as e:
        print(f"(rewrite failed: {e}; using original question)")
        return user_question

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rewritten = lines[-1] if lines else user_question

    # Strip accidental "Output:" prefix
    if rewritten.lower().startswith("output:"):
        rewritten = rewritten[len("output:"):].strip()

    # Safety net against empty or runaway rewrites
    if not rewritten or len(rewritten) > 3 * len(user_question) + 150:
        return user_question
    return rewritten


# ---------------------------------------------------------------------------
# Step 2: retrieval (multi-query, skip bibliography chunks)
# ---------------------------------------------------------------------------
def is_reference_chunk(text):
    """Wikipedia-style citation lists: many URLs, dates, titles, no real content."""
    return text.count("http") >= 2 or "Archived from the original" in text


def retrieve(search_question, user_question):
    queries = [search_question]
    if chat_history:
        # Second query: previous question + follow-up keeps the original topic words
        queries.append(f"{chat_history[-1][0]} {user_question}")

    per_query = []
    for q in queries:
        results = retriever.invoke(q)
        per_query.append([d for d in results if not is_reference_chunk(d.page_content)])

    # Interleave the result lists and drop duplicates
    merged, seen = [], set()
    for i in range(max(len(r) for r in per_query)):
        for results in per_query:
            if i < len(results) and results[i].page_content not in seen:
                seen.add(results[i].page_content)
                merged.append(results[i])
    return merged[:TOP_K]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def ask_question(user_question):
    print(f"\n--- You asked: {user_question} ---")

    # Step 1: standalone question
    search_question = rewrite_question(user_question)
    if search_question != user_question:
        print(f"Searching for: {search_question}")

    # Step 2: retrieve
    docs = retrieve(search_question, user_question)
    print(f"Found {len(docs)} relevant documents:")
    for i, doc in enumerate(docs, 1):
        if DEBUG:
            print(f"  Doc {i}: {doc.page_content}\n")
        else:
            preview = " ".join(doc.page_content.split()[:15])
            print(f"  Doc {i}: {preview}...")

    if not docs:
        print(f"\nAnswer: {NO_INFO}")
        return NO_INFO

    # Step 3: build grounded prompt (no chat history here; the standalone
    # question already carries the context, and old answers would compete
    # with the retrieved documents)
    context_text = "\n\n".join(
        f"[{i}] {doc.page_content}" for i, doc in enumerate(docs, 1)
    )
    answer_messages = [
        SystemMessage(content=ANSWER_SYSTEM),
        HumanMessage(
            content=f"Documents:\n{context_text}\n\nQuestion: {search_question}"
        ),
    ]

    # Step 4: answer
    answer = model.invoke(answer_messages).content.strip()

    # Step 5: remember only successful answers
    if NO_INFO not in answer:
        chat_history.append((user_question, answer))

    print(f"\nAnswer: {answer}")
    return answer


def start_chat():
    print("Ask me questions! Type 'quit' to exit (or 'clear' to reset history).")

    while True:
        question = input("\nYour question: ").strip()

        if not question:
            continue
        if question.lower() == "quit":
            print("Goodbye!")
            break
        if question.lower() == "clear":
            chat_history.clear()
            print("Chat history cleared.")
            continue

        ask_question(question)


if __name__ == "__main__":
    start_chat()