import os
from dotenv import load_dotenv
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredExcelLoader,
    UnstructuredWordDocumentLoader,
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def load_document(path: str):
    ext = path.lower()

    if ext.endswith(".pdf"):
        return PyPDFLoader(path).load()

    elif ext.endswith((".xlsx", ".xls")):
        return UnstructuredExcelLoader(path).load()

    elif ext.endswith((".docx", ".doc")):
        return UnstructuredWordDocumentLoader(path).load()

    else:
        raise ValueError("Unsupported file type")

def summarize_document(file_path: str):
    docs = load_document(file_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    combined_text = "\n\n".join(c.page_content for c in chunks[:6])

    prompt = f"""
You are an aviation compliance AI.

Summarize the following document clearly and professionally.
Focus on:
- Purpose
- Key changes
- Compliance or safety impact

Document:
{combined_text}
"""

    response = llm.invoke(prompt)
    return response.content


if __name__ == "__main__":
    file_path = input("Enter full file path to summarize: ").strip()

    if not os.path.exists(file_path):
        print("❌ File not found")
        exit()

    print("\n📄 Generating summary...\n")
    print(summarize_document(file_path))

