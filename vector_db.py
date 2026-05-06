import chromadb
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "games"


def get_embedding_model() -> SentenceTransformer:
    """Charge et retourne le modèle d'embedding."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_chroma_collection(embedding_model: SentenceTransformer) -> chromadb.Collection:
    """Initialise le client ChromaDB et retourne la collection."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return chroma_client.get_or_create_collection(COLLECTION_NAME)


def compute_embeddings(embedding_model: SentenceTransformer, chunks: list[str]) -> list:
    """Calcule les embeddings d'une liste de chunks."""
    return embedding_model.encode(
        chunks,
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=True
    ).tolist()


def sanitize_metadata(metadata: dict) -> dict:
    """Remplace les valeurs None par des valeurs par défaut acceptées par ChromaDB."""
    return {
        key: ("" if not isinstance(value, (int, float)) else 0) if value is None else value
        for key, value in metadata.items()
    }


def index_documents(
    documents: list[dict],
    embedding_model: SentenceTransformer,
    collection: chromadb.Collection,
    batch_size: int = 5000
) -> None:
    """
    Indexe une liste de documents dans ChromaDB par batches.
    Chaque document doit avoir les clés : id, contenu, metadata.
    """
    contents = [doc["contenu"] for doc in documents]
    embeddings = compute_embeddings(embedding_model, contents)

    for i in range(0, len(documents), batch_size):
        batch_documents = documents[i:i + batch_size]
        batch_contents = contents[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]

        collection.add(
            ids=[doc["id"] for doc in batch_documents],
            documents=batch_contents,
            embeddings=batch_embeddings,
            metadatas=[sanitize_metadata(doc["metadata"]) for doc in batch_documents]
        )
        print(f"  Batch indexé : {min(i + batch_size, len(documents))}/{len(documents)} documents.")

    print(f"{len(documents)} documents indexés dans ChromaDB.")

def retrieve_relevant_chunks(
    question: str,
    embedding_model: SentenceTransformer,
    collection: chromadb.Collection,
    n_results: int = 3
) -> tuple[list, list]:
    """
    Recherche les n chunks les plus pertinents pour une question.
    Retourne les documents et leurs métadonnées.
    """
    question_embedding = compute_embeddings(embedding_model, [question])[0]
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results
    )
    return results["documents"][0], results["metadatas"][0]