"""Comparison script to demonstrate both LangChain and ADK pipelines."""

import sys

# Reconfigure stdout for UTF-8 to support emojis and non-ASCII output on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def show_comparison():
    """Display a comparison of both pipeline approaches."""
    
    print_header("AI Agent Pipeline - Framework Comparison")
    
    print("\n📊 ARCHITECTURE COMPARISON\n")
    
    print("┌─────────────────────────────────────────────────────────────────────┐")
    print("│                    LangChain/LangGraph Pipeline                     │")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print("│ • Uses StateGraph for workflow orchestration                        │")
    print("│ • Manual state management with TypedDict                            │")
    print("│ • Explicit edge definitions: START → rag → content → email → END   │")
    print("│ • Function-based node wrappers                                      │")
    print("│ • Great for complex, conditional workflows                          │")
    print("└─────────────────────────────────────────────────────────────────────┘")
    
    print("\n┌─────────────────────────────────────────────────────────────────────┐")
    print("│                    Google ADK Pipeline                              │")
    print("├─────────────────────────────────────────────────────────────────────┤")
    print("│ • Uses LlmAgent for each specialized role                           │")
    print("│ • SequentialAgent for automatic orchestration                       │")
    print("│ • Native state management (no manual passing)                       │")
    print("│ • FunctionTool wrappers for agent capabilities                      │")
    print("│ • Code-first, modular approach                                      │")
    print("└─────────────────────────────────────────────────────────────────────┘")
    
    print("\n🔄 WORKFLOW EXECUTION\n")
    
    print("Both pipelines execute the same 3-stage workflow:")
    print("  1️⃣  RAG Agent      → Retrieves information from documents")
    print("  2️⃣  Content Agent  → Transforms into professional HTML report")
    print("  3️⃣  Email Agent    → Sends report via Gmail SMTP")
    
    print("\n⚖️  WHEN TO USE EACH\n")
    
    print("Use LangChain/LangGraph when:")
    print("  ✓ You need conditional branching (if/else logic)")
    print("  ✓ You want explicit control over state transitions")
    print("  ✓ You need complex graph structures (loops, parallel paths)")
    print("  ✓ You prefer mature ecosystem with extensive docs")
    
    print("\nUse Google ADK when:")
    print("  ✓ You have linear, sequential workflows")
    print("  ✓ You want cleaner, more modular code")
    print("  ✓ You need native multi-agent orchestration")
    print("  ✓ You plan to deploy to Vertex AI Agent Engine")
    
    print("\n📈 PERFORMANCE & FEATURES\n")
    
    comparison_table = [
        ("Feature", "LangChain", "Google ADK"),
        ("-" * 25, "-" * 20, "-" * 20),
        ("State Management", "Manual (TypedDict)", "Automatic"),
        ("Agent Definition", "Function wrappers", "LlmAgent class"),
        ("Tool Integration", "Direct calls", "FunctionTool"),
        ("Orchestration", "Explicit edges", "SequentialAgent"),
        ("Code Complexity", "Medium", "Low"),
        ("Flexibility", "High", "Medium"),
        ("Learning Curve", "Moderate", "Easy"),
        ("Cloud Deployment", "Custom", "Vertex AI native"),
    ]
    
    for row in comparison_table:
        print(f"  {row[0]:<25} {row[1]:<20} {row[2]:<20}")
    
    print("\n🚀 QUICK START\n")
    print("  LangChain Pipeline:  python pipeline_langchain.py")
    print("  Google ADK Pipeline: python pipeline_adk.py")
    print("  Test All Agents:     python test_agents.py")
    
    print("\n💡 TIP: Both pipelines use the same underlying agents!")
    print("   The difference is only in how they orchestrate the workflow.\n")
    
    print_header("Ready to run a pipeline?")
    print("\nChoose your framework:")
    print("  1. LangChain/LangGraph (explicit control)")
    print("  2. Google ADK (modular & clean)")
    print("  3. Exit")
    
    choice = input("\nEnter your choice (1-3): ").strip()
    
    if choice == "1":
        print("\n🚀 Launching LangChain pipeline...\n")
        import pipeline_langchain
        pipeline_langchain.main()
        return
    elif choice == "2":
        print("\n🚀 Launching Google ADK pipeline...\n")
        import pipeline_adk
        pipeline_adk.main()
        return
    elif choice == "3":
        print("\n👋 Goodbye!\n")
        sys.exit(0)
    else:
        print("\n❌ Invalid choice. Exiting.\n")
        sys.exit(1)


if __name__ == "__main__":
    try:
        show_comparison()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!\n")
        sys.exit(0)
