"""Google ADK Pipeline for AI Agents.

Orchestrates the execution of RAG -> Content -> Email agents
using Google's Agent Development Kit (ADK) with LlmAgent and SequentialAgent.
"""

import os
import sys
import asyncio
from typing import Optional
from dotenv import load_dotenv

# Reconfigure stdout for UTF-8 to support emojis and non-ASCII output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Load environment variables
load_dotenv()

# Try to import ADK components
try:
    from google.adk.agents import LlmAgent, SequentialAgent
    from google.adk.tools import FunctionTool
    from google.adk.runners import InMemoryRunner
    from google.adk.models.lite_llm import LiteLlm
    ADK_AVAILABLE = True
except ImportError:
    ADK_AVAILABLE = False
    print("Warning: google-adk not installed. Run: pip install google-adk")

if ADK_AVAILABLE:
    # Monkey-patch LiteLlm.generate_content_async to handle 429 Rate Limits / ResourceExhausted
    original_generate = LiteLlm.generate_content_async

    async def patched_generate(self, llm_request, stream=False):
        attempts = 5
        for attempt in range(attempts):
            try:
                responses = []
                async for response in original_generate(self, llm_request, stream):
                    responses.append(response)
                for resp in responses:
                    yield resp
                return
            except Exception as e:
                is_rate_limit = False
                err_name = type(e).__name__
                err_msg = str(e)
                if 'RateLimit' in err_name or '429' in err_msg or 'ResourceExhausted' in err_msg or 'rate_limit' in err_msg.lower():
                    is_rate_limit = True
                
                if is_rate_limit and attempt < attempts - 1:
                    retry_delay = 5.0 * (2 ** attempt)
                    print(f"\n⚠️ Groq/LiteLlm 429 Rate Limit hit. Retrying in {retry_delay:.2f} seconds... (Attempt {attempt + 1}/{attempts})")
                    await asyncio.sleep(retry_delay)
                else:
                    raise e

    LiteLlm.generate_content_async = patched_generate

# Import our existing agent logic
import rag_agent
from rag_agent import load_pdf
from content_agent import content_agent
from email_agent import email_agent


# ============================================================================
# CUSTOM TOOLS FOR ADK AGENTS
# ============================================================================

def rag_search_tool(query: str) -> str:
    """Search through loaded PDF documents and retrieve relevant information.
    
    Args:
        query: The search query or question to find information about.
        
    Returns:
        Relevant information from the loaded documents or a message that no document is loaded.
    """
    if rag_agent.vector_store is None:
        return "No documents are currently loaded. You must answer using your general knowledge."
    return rag_agent.rag_agent(query)


def write_professional_report_tool(raw_text: str) -> str:
    """Transform raw factual information into a well-structured, professional HTML report.
    
    Args:
        raw_text: Raw factual information or rough notes to be transformed.
        
    Returns:
        A professionally formatted HTML report.
    """
    return content_agent(raw_text)


def send_email_tool(content: str, subject: str = "AI Agent Pipeline Report") -> str:
    """Send an email with the provided content via Gmail SMTP.
    
    Args:
        content: The email content (HTML format supported).
        subject: The email subject line.
        
    Returns:
        Status message indicating success or failure.
    """
    return email_agent(content, subject)


# ============================================================================
# ADK AGENT DEFINITIONS
# ============================================================================

def create_adk_pipeline():
    """Create and return the ADK-based multi-agent pipeline."""
    
    if not ADK_AVAILABLE:
        raise ImportError("google-adk is not installed. Run: pip install google-adk")
    
    # Configure LiteLlm with Groq model
    groq_model = LiteLlm(model="groq/llama-3.3-70b-versatile")
    
    # Create function tools from our existing agent functions
    rag_tool = FunctionTool(rag_search_tool)
    content_tool = FunctionTool(write_professional_report_tool)
    email_tool = FunctionTool(send_email_tool)
    
    # Agent 1: RAG Agent - Retrieves information from documents
    rag_llm_agent = LlmAgent(
        name="rag_researcher",
        model=groq_model,
        instruction="""You are a Research Specialist focused on information retrieval.
        
Your task:
1. ALWAYS call the rag_search_tool first to check if documents are loaded and retrieve relevant information.
2. If the tool indicates that no documents are loaded, answer the user's query based on your general knowledge.
3. Provide clear, factual answers with proper context.
4. Keep responses concise but complete.

Output your findings as raw facts and information.""",
        tools=[rag_tool]
    )
    
    # Agent 2: Content Agent - Transforms raw info into professional reports
    content_llm_agent = LlmAgent(
        name="content_writer",
        model=groq_model,
        instruction="""You are a Professional Technical Writer and Communications Expert.
 
Your task:
1. Take the raw factual information from the previous agent
2. Use the write_professional_report_tool to transform it into a polished report
3. Ensure the output is in HTML format with proper structure
4. Maintain all factual accuracy while improving readability
 
Output the final professional HTML report.""",
        tools=[content_tool]
    )
    
    # Agent 3: Email Agent - Sends the final report via email
    email_llm_agent = LlmAgent(
        name="email_sender",
        model=groq_model,
        instruction="""You are an Email Communications Specialist.
 
Your task:
1. Receive the professional report from the previous agent
2. Generate a concise, professional email subject line (under 8 words)
3. Use the send_email_tool to send the report
4. Report the status of the email delivery
 
Be professional and ensure the subject line accurately reflects the report content.""",
        tools=[email_tool]
    )
    
    # Create Sequential Workflow - Agents execute in order
    # SequentialAgent automatically orchestrates sub_agents in sequence
    pipeline = SequentialAgent(
        name="ai_agent_pipeline",
        sub_agents=[rag_llm_agent, content_llm_agent, email_llm_agent]
    )
    
    return pipeline


# ============================================================================
# PIPELINE EXECUTION
# ============================================================================

def run_adk_pipeline(query: str):
    """Run the complete ADK-based pipeline."""
    
    if not ADK_AVAILABLE:
        print("\n" + "=" * 60)
        print("  ERROR: Google ADK Not Installed")
        print("=" * 60)
        print("\nTo use the ADK pipeline, install it with:")
        print("  pip install google-adk")
        print("\nAlternatively, use the LangChain pipeline:")
        print("  python pipeline_langchain.py")
        print("=" * 60 + "\n")
        return
    
    print("\n" + "=" * 60)
    print("  Starting Google ADK Multi-Agent Pipeline")
    print("=" * 60)
    print("\nPipeline Flow:")
    print("  1. RAG Agent → Retrieves relevant information")
    print("  2. Content Agent → Writes professional report")
    print("  3. Email Agent → Sends report via email")
    print("=" * 60 + "\n")
    
    try:
        # Create the pipeline agent
        pipeline_agent = create_adk_pipeline()
        
        # Initialize the runner
        runner = InMemoryRunner(agent=pipeline_agent, app_name="adk_pipeline")
        
        # Execute the pipeline with the user query
        print(f"Processing query: '{query}'\n")
        
        async def execute_adk():
            return await runner.run_debug(query, quiet=True)
            
        asyncio.run(execute_adk())
        
        print("\n" + "=" * 60)
        print("  Pipeline Execution Complete")
        print("=" * 60)
        print("\n[Report sent directly to your email inbox!]")
        print("\n" + "=" * 60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Pipeline execution failed: {type(e).__name__}: {e}\n")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    print("=" * 60)
    print("  Google ADK AI Agent Pipeline")
    print("=" * 60)
    print("\nThis pipeline uses Google's Agent Development Kit (ADK)")
    print("to orchestrate: Research (RAG) → Write (Content) → Send (Email)")
    print("\nFeatures:")
    print("  • Modular LlmAgent architecture")
    print("  • Custom tools for each agent")
    print("  • SequentialAgent for workflow orchestration")
    print("  • Native state management")
    print("=" * 60)
    
    # Optional: Pre-load a document context
    pdf_path = input("\n[Optional] Enter a PDF file path to load for context (or press Enter to skip): ").strip().strip('"').strip("'")
    if pdf_path:
        try:
            load_pdf(pdf_path)
            print("✅ Context document loaded for the RAG agent.\n")
        except Exception as e:
            print(f"❌ Error loading PDF: {e}\n")
    
    # Main query loop
    while True:
        user_query = input("\nEnter your topic or query (or 'quit' to exit): ").strip()
        if not user_query:
            continue
        if user_query.lower() == "quit":
            print("\nGoodbye! 👋\n")
            break
        
        # Run the ADK pipeline
        run_adk_pipeline(user_query)


if __name__ == "__main__":
    main()
