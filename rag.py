import os
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb

from vector_db import retrieve_relevant_chunks

load_dotenv()

GROQ_MODEL = "llama-3.3-70b-versatile"
CONTEXT_FILE_PATH = "context.txt"


def load_system_prompt() -> str:
    """Charge le prompt système depuis context.txt."""
    with open(CONTEXT_FILE_PATH, "r", encoding="utf-8") as f:
        return f.read()


def format_chunks_for_prompt(chunks: list[str], metadatas: list[dict]) -> str:
    """Formate les chunks récupérés pour les injecter dans le prompt système."""
    formatted = []
    for chunk, metadata in zip(chunks, metadatas):
        formatted.append(
            f"--- {metadata.get('titre', 'Inconnu')} "
            f"(Note : {metadata.get('note_rawg', 'N/A')}/5 | "
            f"Metacritic : {metadata.get('note_metacritic', 'N/A')} | "
            f"Plateformes : {metadata.get('plateformes', 'N/A')}) ---\n"
            f"{chunk}"
        )
    return "\n\n".join(formatted)


def build_system_prompt(
    question: str,
    embedding_model: SentenceTransformer,
    collection: chromadb.Collection
) -> str:
    """Construit le prompt système enrichi avec les chunks pertinents."""
    chunks, metadatas = retrieve_relevant_chunks(question, embedding_model, collection, n_results=10)
    formatted_chunks = format_chunks_for_prompt(chunks, metadatas)
    return load_system_prompt().replace("{{chunks}}", formatted_chunks)


def answer_question(
    question: str,
    embedding_model: SentenceTransformer,
    collection: chromadb.Collection
) -> str:
    """Génère une réponse à la question en utilisant Groq + RAG."""
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    system_prompt = build_system_prompt(question, embedding_model, collection)

    chat_completion = groq_client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        model=GROQ_MODEL
    )
    return chat_completion.choices[0].message.content
