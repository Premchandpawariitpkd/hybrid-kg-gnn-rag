from packages.token_scraper import token
import httpx
from langchain_openai import ChatOpenAI


def initialize_infineon_llm_client(model="gpt-5"):
    print("Initializing Infineon LLM client...")
    key = token("https://gpt4ifx.icp.infineon.com")
    if not key:
        raise ValueError("Failed to retrieve API key.")
    client = ChatOpenAI(
        api_key=key,
        base_url="https://gpt4ifx.icp.infineon.com",
        default_headers={'Authorization': f"Bearer {key}"},
        http_client=httpx.Client(verify="./ca-bundle.crt"),
        model=model,
        temperature=0,
        max_tokens=13000,
    )
    print("Infineon LLM client initialized successfully.")
    return client


def ask_llm(question, client):
    response = client.invoke(question)
    return response


if __name__ == "__main__":
    client = initialize_infineon_llm_client()
    question = "What is the capital of France?"
    answer = ask_llm(question, client)
    print("LLM Answer:", answer)


