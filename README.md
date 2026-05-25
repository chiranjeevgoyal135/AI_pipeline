# Groq-Powered Multi-Agent Pipeline Comparison

A modular multi-agent system that orchestrates **RAG (Retrieval-Augmented Generation)**, **Professional Report Generation**, and **SMTP Email Delivery**. It provides a comparative look at two distinct agent orchestration frameworks: **LangChain/LangGraph** and the **Google Agent Development Kit (ADK)**. 

Both pipelines utilize the **Groq API** (`llama-3.3-70b-versatile` model) as their core LLM backend, demonstrating how both frameworks can run seamlessly on non-Google providers.

---

## 🎯 Pipeline Workflow

Both implementations execute a sequential 3-stage agent workflow:
1. **RAG Researcher**: Uses a local HuggingFace embedding model (`all-MiniLM-L6-v2`) and FAISS vector store to fetch relevant contexts from loaded PDF documents. If no PDF is loaded, it falls back to answering via general knowledge.
2. **Content Writer**: Takes the raw research notes and formats them into a polished, structured professional HTML report.
3. **Email Sender**: Generates a summarized email subject line and sends the HTML report via Gmail SMTP.

---

## 🏗️ Orchestration Approaches

### 1. LangChain / LangGraph (`pipeline_langchain.py`)
- Uses LangGraph's `StateGraph` for linear workflow orchestration.
- Explicit edge routing: `START` ➔ `RAG Node` ➔ `Content Node` ➔ `Email Node` ➔ `END`.
- Explicit state management using python `TypedDict`.

### 2. Google ADK (`pipeline_adk.py`)
- Uses Google's Agent Development Kit (ADK).
- Higher-level modularity with `LlmAgent` classes and custom `FunctionTool` wrappers.
- Orchestered automatically using a `SequentialAgent`.
- Integrated with `LiteLlm` under the hood to query Groq model endpoints.

---

## 📁 Clean Project Structure

```
ai_agent_pipeline/
├── compare_pipelines.py     # Interactive framework selector (Run this!)
├── pipeline_langchain.py    # LangGraph pipeline runner
├── pipeline_adk.py          # Google ADK pipeline runner
├── rag_agent.py             # Retriever agent & local FAISS document indexer
├── content_agent.py         # Report generation agent (Groq llama-3.3-70b)
├── email_agent.py           # Gmail SMTP email dispatcher
├── requirements.txt         # Project python dependencies
├── .env                     # API keys and SMTP credentials configuration
├── sample.pdf               # A sample document to load for RAG testing
└── README.md                # This file
```

---

## 📦 Installation & Setup

### 1. Clone & Setup Virtual Environment
```bash
# Create environment
python -m venv .venv

# Activate on Windows
.venv\Scripts\activate

# Activate on macOS/Linux
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Credentials (`.env`)
Create a `.env` file in the root directory:
```env
# Groq API Key
GROQ_API_KEY=gsk_your_groq_api_key_here

# Gmail SMTP Configuration (Use App Password, NOT actual password)
EMAIL_SENDER=sender_email@gmail.com
EMAIL_PASSWORD=four_block_smtp_app_password
EMAIL_RECIPIENT=recipient_email@gmail.com
```
*Note: Generating a Gmail App Password requires enabling 2-Factor Authentication on your Google Account.*

---

## 🚀 Execution

Launch the interactive comparison menu:
```bash
python compare_pipelines.py
```
This utility presents a comparison of the frameworks' features and lets you launch either the **LangChain** or the **Google ADK** pipeline. Both pipelines will:
1. Ask if you want to load a PDF document (e.g. `sample.pdf`) for the session.
2. Accept a custom topic query.
3. Quietly execute the agent workflow.
4. Send the compiled report directly to your configured recipient email.
