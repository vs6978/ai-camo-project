import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import Docx2txtLoader

load_dotenv()

RISK_DIR = "/Users/veereshsingh0412/Library/CloudStorage/Dropbox-AIRWORTHINESSM.C./AIRWORTHINESS MANAGEMENT COMPANY_Compliance_Monitoring_SMS/SMS/Risk analysis/CHANGES_IMPACT_EVALUATION_FORMS/2023-2024-2025"

documents = []
for file in os.listdir(RISK_DIR):
    if file.endswith('.docx'):
        path = os.path.join(RISK_DIR, file)
        print(f"Loading: {file}")
        try:
            loader = Docx2txtLoader(path)
            documents.extend(loader.load())
        except Exception as e:
            print(f"  ERROR: {e}")

print(f"\n✅ Loaded {len(documents)} risk assessment documents")

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(documents)
print(f"✂️ Created {len(chunks)} chunks")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
db = FAISS.from_documents(chunks, embeddings)
db.save_local("faiss_risk_test")

print("✅ Test database created: faiss_risk_test/")