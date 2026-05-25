"""Content Generation Agent.

An agent that takes raw factual information and rewrites it into 
a structured, professional report style.
"""

import os
import warnings
import logging

# Suppress warnings and noisy logs
warnings.filterwarnings("ignore")
logging.disable(logging.ERROR)
os.environ["GRPC_VERBOSITY"] = "NONE"

from dotenv import load_dotenv
from tenacity import retry, wait_random_exponential, stop_after_attempt
from groq import Groq

# Load environment variables
load_dotenv()

CONTENT_PROMPT = """You are an expert Technical Writer and Communications Professional.
Your task is to take the following raw factual input and rewrite it into a well-structured, 
professional report.

Instructions:
1. Adopt a formal, objective, and authoritative tone suitable for professional audiences.
2. Structure your output into clear paragraphs with descriptive headings.
3. Improve sentence structure, flow, and clarity.
4. Do NOT add any new facts or information that isn't present in the input.
5. Correct any spelling or grammatical errors.
6. OUTPUT STRICTLY IN HTML FORMAT. Use <h2>, <h3>, <p>, <ul>, <li>, and <strong> tags for styling. Do NOT use markdown. Do NOT wrap the output in ```html blocks, just return the raw HTML.

Raw Factual Input:
{text}

Professional Report:"""


def content_agent(text: str) -> str:
    """Take factual input and rewrite it into a professional report style.

    Args:
        text: Raw factual information or rough notes.

    Returns:
        A professionally formatted and written report summarizing the input.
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
        # Build the prompt
        prompt = CONTENT_PROMPT.format(text=text)
        
        # Generate the response
        return generate_with_retry(prompt)
        
    except Exception as e:
        return f"Error generating content: {type(e).__name__}: {e}"


if __name__ == "__main__":
    print("=" * 60)
    print("  Content Agent - Professional Report Writer")
    print("=" * 60)
    
    print("\nEnter some raw facts or rough notes (press Enter on an empty line to finish):")
    
    input_lines = []
    while True:
        line = input()
        if not line.strip():
            break
        input_lines.append(line)
        
    raw_text = "\n".join(input_lines)
    
    if raw_text.strip():
        print("\nProcessing...")
        report = content_agent(raw_text)
        print("\n" + "=" * 60)
        print("                   FINAL REPORT")
        print("=" * 60)
        print(report)
        print("=" * 60 + "\n")
    else:
        print("No input provided.")
