import os

from dotenv import load_dotenv

# Ensure .env is loaded from this file's directory regardless of where terminal is opened
base_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(base_dir, ".env"), override=True)

from llm_client import GeminiProvider, OllamaProvider, LLMClient
from usage_logger import UsageLogger

usage_logger = UsageLogger()

try:
    provider_name = input("Choose provider (gemini/ollama) [default: gemini]: ").strip().lower()
    if not provider_name:
        provider_name = "gemini"

    if provider_name == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in .env")
        provider = GeminiProvider(api_key)

    elif provider_name == "ollama":
        provider = OllamaProvider("llama3.2")

    else:
        raise ValueError(f"Invalid provider '{provider_name}'. Please select 'gemini' or 'ollama'.")

    client = LLMClient(provider, usage_logger)

    prompt = input("Enter your question [default: What is Artificial Intelligence?]: ").strip()
    if not prompt:
        prompt = "What is Artificial Intelligence? Explain in simple terms."

    print("\nCalling LLM...")
    answer = client.generate(prompt)

    print("\nLLM Response:")
    print(answer)

finally:
    usage_logger.close()
