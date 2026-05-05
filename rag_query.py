print("🔥 RUNNING FILE:", __file__)

import os
from dotenv import load_dotenv
load_dotenv()

from collections import defaultdict
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, ChatOllama
import re

# =============================
# CONFIG
# =============================
INDEX_ROOT = "faiss_indexes"
ROUTING_K = 15
SEARCH_K = 60
MAX_DOCS = 2
MAX_CHUNKS_PER_DOC = 15
CONFIDENCE_THRESHOLD = 0.15
DOMAIN_BOOST_WEIGHT = 0.25

# =============================
# LOAD MODELS
# =============================
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# ⚠️ LLM is optional (disabled for evaluation speed)
USE_LLM = False
if USE_LLM:
    llm = ChatOllama(model="llama3", temperature=0)

# =============================
# LOAD INDEXES
# =============================
indexes = {}

if not os.path.exists(INDEX_ROOT):
    raise RuntimeError("❌ faiss_indexes folder not found. Run rag_ingest.py first.")

for folder in os.listdir(INDEX_ROOT):
    path = os.path.join(INDEX_ROOT, folder)
    if os.path.isdir(path):
        indexes[folder] = FAISS.load_local(
            path,
            embeddings,
            allow_dangerous_deserialization=True
        )

if not indexes:
    raise RuntimeError("❌ No indexes found.")

print(f"✅ Loaded domains: {list(indexes.keys())}")

# =============================
# PROMPT (only used if LLM ON)
# =============================
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are an AMC internal aviation compliance AI.

STRICT RULES:
- Answer ONLY from provided excerpts.
- Do NOT use external knowledge.
"""),
    ("human", """
Question:
{question}

Context:
{context}

Answer:
""")
])

# =============================
# UTIL FUNCTIONS
# =============================
def normalize_query(q):
    return re.sub(r"\s+", " ", q.lower()).strip()


def build_context(docs):
    grouped = defaultdict(list)

    for d in docs:
        grouped[d.metadata.get("relative_path", "Unknown")].append(d.page_content)

    blocks = []
    for src, chunks in grouped.items():
        combined = " ".join(chunks)[:4000]
        blocks.append(combined)

    return "\n".join(blocks)


# =============================
# MAIN FUNCTION
# =============================
def ask_ai(question):

    print(f"⚡ Processing: {question}")

    question = normalize_query(question)

    # -------------------------
    # STEP 1: DOMAIN ROUTING
    # -------------------------
    domain_scores = {}

    for folder, index in indexes.items():
        results = index.similarity_search_with_score(question, k=ROUTING_K)

        if not results:
            continue

        avg_score = sum(1 / (1 + dist) for _, dist in results) / len(results)

        if any(token in folder.lower() for token in question.split()):
            avg_score += 0.05

        domain_scores[folder] = avg_score

    if not domain_scores:
        return "no domain found"

    best_domain = max(domain_scores, key=domain_scores.get)

    if domain_scores[best_domain] < CONFIDENCE_THRESHOLD:
        return "no relevant info"

    print(f"🔎 Routed to domain: {best_domain}")

    # -------------------------
    # STEP 2: RETRIEVAL
    # -------------------------
    results = indexes[best_domain].similarity_search_with_score(
        question,
        k=SEARCH_K
    )

    if not results:
        return "no info found"

    docs = [doc for doc, _ in results[:MAX_CHUNKS_PER_DOC]]

    context = build_context(docs)

    # =========================
    # 🔥 FAST MODE (EVALUATION)
    # =========================
    if not USE_LLM:
        return context.lower()

    # =========================
    # 🧠 LLM MODE (OPTIONAL)
    # =========================
    response = llm.invoke(
        rag_prompt.format_messages(
            question=question,
            context=context
        )
    )

    return response.content


# =============================
# CLI MODE
# =============================
if __name__ == "__main__":
    print("\n✈️ AMC AI Assistant")
    print("Type 'exit' to quit\n")

    while True:
        q = input("Ask a question: ").strip()
        if q.lower() in {"exit", "quit"}:
            break

        print(ask_ai(q))