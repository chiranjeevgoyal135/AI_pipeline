"""LangGraph Pipeline for AI Agents.

Orchestrates the execution of rag_agent -> content_agent -> email_agent
into a unified, linear graph workflow.
"""

import sys
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END

# Reconfigure stdout for UTF-8 to support emojis and non-ASCII output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Import our individual agents
from rag_agent import rag_agent, load_pdf
from content_agent import content_agent
from email_agent import email_agent
from tenacity import retry, wait_random_exponential, stop_after_attempt
from groq import Groq

# 1. Define the State for our graph
class AgentState(TypedDict):
    user_query: str
    rag_output: Optional[str]
    final_content: Optional[str]
    email_status: Optional[str]


# 2. Define the Graph Nodes (Agent Wrappers)
def node_rag(state: AgentState):
    print("\n[Node 1: RAG] Fetching context and retrieving raw facts...")
    answer = rag_agent(state["user_query"])
    return {"rag_output": answer}


def node_content(state: AgentState):
    print("\n[Node 2: Content] Rewriting facts into a professional report...")
    report = content_agent(state.get("rag_output", ""))
    return {"final_content": report}


def node_email(state: AgentState):
    print("\n[Node 3: Email] Generating subject and sending the final email...")
    
    # Generate a dynamic, generalized subject line using the LLM
    try:
        @retry(
            wait=wait_random_exponential(multiplier=1, max=10),
            stop=stop_after_attempt(5),
            retry=lambda e: 'RateLimitError' in type(e).__name__ or '429' in str(e)
        )
        def generate_with_retry(prompt_text):
            import os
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

        prompt = (
            "Generate a professional, generalized email subject line (under 8 words) "
            "that summarizes the following report. Respond ONLY with the subject line, "
            "no quotes, no prefixes.\n\n"
            f"Report content:\n{state.get('final_content', '')}"
        )
        subject_text = generate_with_retry(prompt)
        subject = subject_text.strip().strip('"').strip("'")
    except Exception:
        # Fallback if API fails
        subject = "AI Generated Research Report"
        
    status = email_agent(state.get("final_content", ""), subject=subject)
    return {"email_status": status}


# 3. Build the LangGraph Workflow
workflow = StateGraph(AgentState)

# Add nodes to graph
workflow.add_node("rag", node_rag)
workflow.add_node("content", node_content)
workflow.add_node("email", node_email)

# Define edges (Linear sequence: START -> rag -> content -> email -> END)
workflow.add_edge(START, "rag")
workflow.add_edge("rag", "content")
workflow.add_edge("content", "email")
workflow.add_edge("email", END)

# Compile the graph
pipeline = workflow.compile()


def run_pipeline(query: str):
    """Run the complete end-to-end pipeline graph."""
    print("\n" + "=" * 60)
    print("  Starting AI Agent LangGraph Pipeline")
    print("=" * 60)
    
    # Initialize the graph state
    initial_state = {"user_query": query}
    
    # Execute the graph
    final_state = pipeline.invoke(initial_state)
    
    print("\n" + "=" * 60)
    print("  Pipeline Execution Complete")
    print("=" * 60)
    print(f"\n[Email Status]: {final_state.get('email_status')}")
    print("\n[Report sent directly to your email inbox!]")
    print("\n" + "=" * 60 + "\n")


def main():
    print("Welcome to the LangGraph AI Agent Pipeline.")
    print("This pipeline will: Research (RAG) -> Write Report (Content) -> Send (Email)")
    
    # Optional: Pre-load a document context if the user wants
    pdf_path = input("\n[Optional] Enter a PDF file path to load for context (or press Enter to skip): ").strip().strip('"').strip("'")
    if pdf_path:
        try:
            load_pdf(pdf_path)
            print("Context document loaded globally for the RAG agent.\n")
        except Exception as e:
            print(f"Error loading PDF: {e}\n")
            
    while True:
        user_query = input("\nEnter your topic or query (or 'quit' to exit): ").strip()
        if not user_query:
            continue
        if user_query.lower() == "quit":
            break
            
        # Trigger the graph pipeline
        run_pipeline(user_query)


if __name__ == "__main__":
    main()
