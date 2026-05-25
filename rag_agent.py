"""RAG (Retrieval-Augmented Generation) Agent.

A complete RAG agent that:
1. Loads PDF documents and splits them into chunks
2. Converts chunks into embeddings (local HuggingFace model)
3. Stores embeddings in a FAISS vector database
4. Retrieves top relevant chunks via similarity search
5. Passes retrieved context to the LLM for a clean, summarized answer
"""

import os
import warnings
import logging

# Suppress warnings and noisy logs
warnings.filterwarnings("ignore")
logging.disable(logging.ERROR)
os.environ["GRPC_VERBOSITY"] = "NONE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import load_dotenv
import google.generativeai as genai
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from tenacity import retry, wait_random_exponential, stop_after_attempt
from groq import Groq

# Load environment variables from .env file
load_dotenv()

# FAISS vector store (initialized when documents are loaded)
vector_store = None

# Local embedding model (runs on your machine, no API needed)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# RAG prompt template for clean, summarized answers
RAG_PROMPT = """You are a helpful AI assistant. Use ONLY the provided context to answer the user's question.

Instructions:
- Provide a clear, well-structured, and summarized answer.
- Use bullet points or numbered lists when appropriate.
- If the context doesn't contain enough information, clearly state that.
- Do NOT make up information not present in the context.
- Keep the answer concise but complete.

Context:
{context}

Question: {query}

Answer:"""


def load_pdf(file_path: str) -> int:
    """Load a PDF, create embeddings, and store in FAISS.

    Args:
        file_path: Path to the PDF file.

    Returns:
        Number of chunks created.
    """
    global vector_store

    file_path = os.path.normpath(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    # Load the PDF using pypdf to avoid importing numpy-heavy loaders at module import time
    try:
        from pypdf import PdfReader
        from langchain_community.vectorstores import FAISS
    except Exception as e:
        raise RuntimeError(
            "Unable to load PDF support. Ensure 'pypdf' and 'langchain_community' are installed and available."
        ) from e

    reader = PdfReader(file_path)
    pages = []
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        pages.append(
            Document(
                page_content=page_text,
                metadata={"source": file_path, "page": page_num},
            )
        )

    # Split into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_documents(pages)

    # Create or update FAISS vector store with embeddings
    if vector_store is None:
        vector_store = FAISS.from_documents(chunks, embeddings)
    else:
        vector_store.add_documents(chunks)

    print(f"  Loaded {len(pages)} pages, split into {len(chunks)} chunks.")
    print(f"  Total vectors in store: {vector_store.index.ntotal}")
    return len(chunks)


def retrieve_chunks(query: str, top_k: int = None) -> list:
    """Retrieve the most relevant chunks from FAISS for a query.

    Args:
        query: The user's question.
        top_k: Number of relevant chunks to retrieve. If None, calculates dynamically.

    Returns:
        List of (document, score) tuples.
    """
    if vector_store is None:
        return []
        
    if top_k is None:
        total_chunks = vector_store.index.ntotal
        # Dynamic retrieval: 15% of total chunks, bounded between 4 and 20
        top_k = max(4, min(20, int(total_chunks * 0.15)))
        print(f"  [Auto-retrieval] Fetching top {top_k} most relevant chunks out of {total_chunks} total.")

    return vector_store.similarity_search_with_score(query, k=top_k)


def rag_agent(query: str, top_k: int = None) -> str:
    """Complete RAG pipeline: retrieve relevant chunks → pass to LLM → return summarized answer.

    Args:
        query: The user's question.
        top_k: Number of relevant chunks to retrieve (None for auto-calculation).

    Returns:
        A clean, summarized answer from the LLM.
    """
    @retry(
        wait=wait_random_exponential(multiplier=1, max=10),
        stop=stop_after_attempt(5),
        retry=lambda e: 'RateLimitError' in type(e).__name__ or '429' in str(e)
    )
    def generate_with_retry(prompt_text):
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": prompt_text,
                }
            ],
            model="llama-3.3-70b-versatile",
        )
        return chat_completion.choices[0].message.content

    try:
        if vector_store is not None:
            # Step 1: Retrieve top relevant chunks via similarity search
            results = retrieve_chunks(query, top_k=top_k)

            # Step 2: Build context from retrieved chunks
            context_parts = []
            for i, (doc, score) in enumerate(results, 1):
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "?")
                context_parts.append(
                    f"[Chunk {i} | Source: {os.path.basename(source)}, Page {int(page) + 1}]\n{doc.page_content}"
                )
            context = "\n\n".join(context_parts)

            # Step 3: Pass context + query to LLM
            prompt = RAG_PROMPT.format(context=context, query=query)
        else:
            prompt = query

        return generate_with_retry(prompt)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def _is_file_path(text: str) -> bool:
    """Check if the input looks like a file path."""
    text = text.strip().strip('"').strip("'")
    return text.endswith(".pdf") and (os.sep in text or "/" in text or "\\" in text)


if __name__ == "__main__":
    print("=" * 60)
    print("  RAG Agent - PDF Question Answering System")
    print("=" * 60)

    # Optionally load a PDF first
    pdf_path = input("\nEnter PDF file path (or press Enter to skip): ").strip().strip('"').strip("'")
    if pdf_path:
        try:
            load_pdf(pdf_path)
            print("  Document loaded successfully!\n")
        except Exception as e:
            print(f"  Error loading PDF: {e}\n")

    # Query loop
    print("Commands: 'load' = load a new PDF | 'clear' = reset documents | 'quit' = exit\n")
    while True:
        user_query = input(">> ").strip()
        if not user_query:
            print("Please enter a valid query.")
            continue
        if user_query.lower() == "quit":
            print("Goodbye!")
            break
        if user_query.lower() == "load":
            new_path = input("Enter PDF file path: ").strip().strip('"').strip("'")
            try:
                load_pdf(new_path)
                print("  Document loaded successfully!\n")
            except Exception as e:
                print(f"  Error loading PDF: {e}\n")
            continue
        if user_query.lower() == "clear":
            vector_store = None
            print("  All documents cleared.\n")
            continue

        # Auto-detect if user accidentally pastes a file path as a query
        if _is_file_path(user_query):
            clean_path = user_query.strip('"').strip("'")
            try:
                load_pdf(clean_path)
                print("  Document loaded successfully!\n")
            except Exception as e:
                print(f"  Error loading PDF: {e}\n")
            continue

        print("Processing...")
        answer = rag_agent(user_query)
        print(f"\n{answer}\n")
