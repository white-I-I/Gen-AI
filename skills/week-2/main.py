import os
from dotenv import load_dotenv

# Ensure .env is loaded from this file's directory
base_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(base_dir, ".env"), override=True)

from llm_client import (
    GeminiProvider,
    OllamaProvider,
    LLMClient
)

provider_name = (
    input("Choose provider (gemini/ollama) [default: gemini]: ").strip().lower()
) or "gemini"

if provider_name == "gemini":
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Gemini API key not found in .env")
    provider = GeminiProvider(api_key)
elif provider_name == "ollama":
    provider = OllamaProvider("llama3.2")
else:
    raise ValueError(f"Invalid provider '{provider_name}'. Please select 'gemini' or 'ollama'.")

client = LLMClient(provider)

prompt = input("Enter your question [default: What is AI?]: ").strip() or "What is AI?"
print("\nCalling LLM...")
answer = client.generate(prompt)

print("\nLLM Response:")
print(answer)

