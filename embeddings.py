
import requests

OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBEDDING_MODEL = "nomic-embed-text"


def get_embedding(text):
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": EMBEDDING_MODEL,
                "prompt": text
            },
            timeout=180
        )

        response.raise_for_status()

        return response.json()["embedding"]

    except requests.exceptions.RequestException as error:
        print(f"Embedding error: {error}")
        return None
