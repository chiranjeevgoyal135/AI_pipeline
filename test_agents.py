"""Test Script for Individual Agents.

Tests the standalone functionality of:
1. RAG Agent (Retrieval-Augmented Generation)
2. Content Agent (Report Writer)
3. Email Agent (SMTP Sender)
"""

import os
from rag_agent import rag_agent
from content_agent import content_agent
from email_agent import email_agent
from dotenv import load_dotenv

load_dotenv()

def test_all_agents():
    print("=" * 60)
    print("  Testing All Pipeline Agents Individually")
    print("=" * 60)
    
    # ---------------------------------------------------------
    # 1. Test RAG Agent
    # ---------------------------------------------------------
    print("\n[1] Testing RAG Agent...")
    rag_query = "What is the capital of France? Answer in one short sentence."
    print(f"Query sent to RAG Agent: '{rag_query}'")
    
    try:
        rag_response = rag_agent(rag_query)
        print("\n--- RAG Agent Output ---")
        print(rag_response.strip())
        print("-" * 24)
        print("✅ RAG Agent tested successfully.")
    except Exception as e:
        print(f"❌ RAG Agent test failed: {e}")

    # ---------------------------------------------------------
    # 2. Test Content Agent
    # ---------------------------------------------------------
    print("\n\n[2] Testing Content Agent...")
    factual_input = "We released the new software update yesterday. Bugs were fixed. Performance increased by 20%."
    print(f"Input facts sent to Content Agent: '{factual_input}'")
    
    try:
        content_response = content_agent(factual_input)
        print("\n--- Content Agent Output ---")
        print(content_response.strip())
        print("-" * 28)
        print("✅ Content Agent tested successfully.")
    except Exception as e:
        print(f"❌ Content Agent test failed: {e}")

    # ---------------------------------------------------------
    # 3. Test Email Agent
    # ---------------------------------------------------------
    print("\n\n[3] Testing Email Agent...")
    email_content = (
        "This is a test email sent from the agent testing script.\n\n"
        "If you are reading this, the Email Agent is working successfully!"
    )
    recipient = os.getenv("EMAIL_RECIPIENT", "Unknown")
    print(f"Sending test email content to recipient ({recipient}) defined in .env...")
    
    try:
        email_response = email_agent(email_content, subject="Agent Pipeline Test")
        print("\n--- Email Agent Output ---")
        print(email_response.strip())
        print("-" * 26)
        if "Success" in email_response:
            print("✅ Email Agent tested successfully.")
        else:
            print("⚠️ Email Agent returned an error or warning (check credentials).")
    except Exception as e:
        print(f"❌ Email Agent test failed: {e}")
        
    print("\n" + "=" * 60)
    print("  All agent tests finished.")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    test_all_agents()
