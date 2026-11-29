import os, cohere
from dotenv import load_dotenv

load_dotenv()
co = cohere.ClientV2(api_key=os.getenv("COHERE_API_KEY"))

# Simulated KV-Cache / Static Context Pinning over Veltrix Static Rulebook
STATIC_RULEBOOK = open("data/veltrix_kyb_rulebook.md").read()

def run_cag_query(query: str):
    prompt = f"STATIC VELTRIX RULEBOOK (SNAPSHOT 00:00 UTC):\n{STATIC_RULEBOOK}\n\nQuestion: {query}"
    chat = co.chat(model="command-a-03-2025", messages=[{"role": "user", "content": prompt}], temperature=0.0)
    return chat.message.content[0].text
