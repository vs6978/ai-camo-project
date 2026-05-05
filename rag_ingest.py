print("🔥 RUNNING FILE:", __file__)

import os
from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredExcelLoader,
    Docx2txtLoader
)

# =============================
# CONFIG
# =============================
DATA_DIR = "/Users/veereshsingh0412/Library/CloudStorage/Dropbox-AIRWORTHINESSM.C./AIRWORTHINESS MANAGEMENT COMPANY_Compliance_Monitoring_SMS"
INDEX_ROOT = "faiss_indexes"

os.makedirs(INDEX_ROOT, exist_ok=True)

# =============================
# LOCAL EMBEDDING MODEL (FAST + STABLE)
# =============================
embeddings = OllamaEmbeddings(model="nomic-embed-text")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=900,
    chunk_overlap=150
)

# =============================
# BUILD INDEX PER TOP FOLDER
# =============================
for top_folder in os.listdir(DATA_DIR):

    folder_path = os.path.join(DATA_DIR, top_folder)

    if not os.path.isdir(folder_path):
        continue

    print(f"\n📂 Processing domain: {top_folder}")

    documents = []

    for root, _, files in os.walk(folder_path):
        for file in files:
            path = os.path.join(root, file)

            loader = None

            if file.lower().endswith(".pdf"):
                loader = PyPDFLoader(path)

            elif file.lower().endswith((".xlsx", ".xls")):
                loader = UnstructuredExcelLoader(path)

            elif file.lower().endswith(".docx"):
                loader = Docx2txtLoader(path)

            if loader:
                try:
                    docs = loader.load()

                    for doc in docs:
                        relative_path = os.path.relpath(path, DATA_DIR)
                        doc.metadata["relative_path"] = relative_path
                        doc.metadata["top_folder"] = top_folder

                    documents.extend(docs)

                except Exception:
                    pass

    if not documents:
        print("⚠️ No documents found in this domain.")
        continue

    print(f"📄 Loaded {len(documents)} documents")

    chunks = splitter.split_documents(documents)
    print(f"✂️ Created {len(chunks)} chunks")

    db = FAISS.from_documents(chunks, embeddings)

    save_path = os.path.join(INDEX_ROOT, top_folder)
    db.save_local(save_path)

    print(f"✅ Saved index → {save_path}")

print("\n🎯 Multi-domain ingestion complete.")
