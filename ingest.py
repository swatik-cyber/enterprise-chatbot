import os
import argparse
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Load environment variables
load_dotenv()

def load_documents(folder_path):
    docs = []
    for file in os.listdir(folder_path):
        path = os.path.join(folder_path, file)
        if file.endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
            docs.extend(loader.load())
        elif file.endswith(".pdf"):
            loader = PyPDFLoader(path)
            docs.extend(loader.load())
    return docs

def split_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return text_splitter.split_documents(docs)

def save_to_faiss(chunks, persist_directory):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("🚨 GEMINI_API_KEY not found in .env file")
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001",
        google_api_key=api_key
    )

    # Create FAISS index
    vectordb = FAISS.from_documents(chunks, embeddings)
    vectordb.save_local(persist_directory)

    print(f"✅ Saved {len(chunks)} chunks into FAISS at {persist_directory}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data", help="Path to documents folder")
    parser.add_argument("--persist", type=str, default="faiss_index", help="Path to save FAISS index")
    args = parser.parse_args()

    print("📂 Loading documents...")
    docs = load_documents(args.data)

    print("✂️ Splitting documents...")
    chunks = split_documents(docs)

    print("💾 Saving to FAISS with Gemini embeddings...")
    save_to_faiss(chunks, args.persist)

    print("✅ Ingestion completed!")
