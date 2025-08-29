import os
from dotenv import load_dotenv
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from google import genai
import numpy as np

# Load environment variables
load_dotenv()
GEMINI_CLIENT_ID = os.getenv("GEMINI_CLIENT_ID")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Directories
INDEX_DIR = "faiss_index"

# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)

# Embed query using Gemini
def embed_query(query: str):
    """Create embedding for a query using Gemini"""
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[query]  # Pass as a list
    )
    return response.embeddings[0].values

# Proper LangChain Embeddings class
class GeminiEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [embed_query(text) for text in texts]

    def embed_query(self, text):
        return embed_query(text)

# Streamlit UI
st.title("💼 Enterprise Chatbot")
st.write("Ask me anything about the documents!")

# Load FAISS index
if not os.path.isdir(INDEX_DIR):
    st.error(f"FAISS index not found in '{INDEX_DIR}'. Run ingest.py first.")
    st.stop()

# Use proper embeddings object
vectorstore = FAISS.load_local(
    INDEX_DIR, embeddings=GeminiEmbeddings(), allow_dangerous_deserialization=True
)

# User input
query = st.text_input("You: ", "")

if query:
    # Generate embedding
    query_embedding = embed_query(query)

    # Ensure numpy array
    query_vector = np.array(query_embedding, dtype=np.float32).reshape(1, -1)

    # Search FAISS
    try:
        docs_and_scores = vectorstore.similarity_search_by_vector(query_vector[0], k=3)
        if docs_and_scores:
            st.markdown("🤖 **Chatbot:**")
            for i, doc in enumerate(docs_and_scores, 1):
                st.write(f"{i}. {doc.page_content}")
        else:
            st.markdown("🤖 **Chatbot:** Sorry, I couldn't find any relevant information.")
    except AssertionError:
        st.error(
            "⚠️ Embedding dimension mismatch! Re-ingest your documents with the same Gemini model."
        )
